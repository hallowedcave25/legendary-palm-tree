"""The main window: pick a dataset, choose what to plot, adjust settings, run."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import flet as ft

from .. import settings as cfg
import cv2

from ..dataset import describe, load_dataset, save_tuning
from ..pipeline import RunOutput, needs_detection, run_analysis
from ..specimen import AutoResult, auto_detect, render_preview
from ..trackers import TrackingError
from ..tracking import Cancelled
from .widgets import CARD_RADIUS, SettingField, chip, info_icon, section

log = logging.getLogger("strain_tracker")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MAX_WIDTH = 940
SEED_COLOR = "#4D5BD6"

METHOD_HINTS = {
    "dot_patch_edges": "Longitudinal strain from the 4 dot patches, lateral strain from the specimen's edge width. "
                       "Best choice for dotted specimens.",
    "dot_patch": "Sub-pixel matching of the pixel patch around each of the 4 dots.",
    "full_field": "Tracks a grid of patches across the whole box. Needs a speckle pattern on the surface.",
    "classic": "The original black-and-white blob method. Useful for comparing with older results.",
}
PLOT_KEYS = (
    ("plot_longitudinal", ft.Icons.STRAIGHTEN),
    ("plot_lateral", ft.Icons.SHOW_CHART),
    ("plot_poisson", ft.Icons.SCATTER_PLOT),
    ("plot_contours", ft.Icons.LAYERS),
)


def open_path(path: Path) -> None:
    """Open a file or folder with the system's default app."""
    if sys.platform.startswith("win"):
        os.startfile(path)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class LogBuffer(logging.Handler):
    """Collects log lines from any thread; the UI drains them on its own loop."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.lines: deque[str] = deque(maxlen=2000)
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))

    def drain(self) -> list[str]:
        out = []
        while self.lines:
            out.append(self.lines.popleft())
        return out


class StrainApp:
    def __init__(self, page: ft.Page):
        self.page = page
        self.values = cfg.load_saved()
        self.fields: dict[str, SettingField] = {}
        self.log_buffer = LogBuffer()
        logging.getLogger("strain_tracker").addHandler(self.log_buffer)
        logging.getLogger("strain_tracker").setLevel(logging.INFO)
        self.running = False
        self.stop_event = threading.Event()
        self.progress = (0, 0)
        self.picker = ft.FilePicker()

    # ------------------------------------------------------------------ setup
    def build(self) -> None:
        page = self.page
        page.title = "Optical Strain Tracker"
        page.theme = ft.Theme(color_scheme_seed=SEED_COLOR, use_material3=True)
        page.dark_theme = ft.Theme(color_scheme_seed=SEED_COLOR, use_material3=True)
        page.theme_mode = ft.ThemeMode.SYSTEM
        page.scroll = ft.ScrollMode.AUTO
        page.padding = ft.Padding.symmetric(horizontal=16, vertical=20)
        page.horizontal_alignment = ft.CrossAxisAlignment.CENTER
        page.bgcolor = ft.Colors.SURFACE
        if not page.web:
            page.window.width, page.window.height = 1000, 920
            page.window.min_width, page.window.min_height = 560, 600

        self.body = ft.Column(spacing=18, width=MAX_WIDTH, controls=[
            self._header(),
            self._dataset_card(),
            self._method_card(),
            self._plots_card(),
            self._settings_card(),
            self._run_card(),
            self._results_card(),
            self._log_card(),
        ])
        page.on_resize = self._fit_width
        page.add(self.body)
        self._fit_width()
        self._refresh_dataset_status()

    def _fit_width(self, _event=None) -> None:
        width = self.page.width or MAX_WIDTH
        self.body.width = min(MAX_WIDTH, max(320, width - 48))
        self.page.update()

    def _field(self, key: str, on_change=None) -> SettingField:
        field = SettingField(cfg.BY_KEY[key], self.values[key], on_change)
        self.fields[key] = field
        return field

    def _grid(self, keys) -> ft.ResponsiveRow:
        return ft.ResponsiveRow(
            spacing=16, run_spacing=14,
            controls=[ft.Container(self._field(k).control, col={"xs": 12, "sm": 6, "md": 4}) for k in keys],
        )

    # ---------------------------------------------------------------- sections
    def _header(self) -> ft.Control:
        self.theme_button = ft.IconButton(ft.Icons.DARK_MODE, tooltip="Light / dark theme",
                                          on_click=self._toggle_theme)
        return ft.Row([
            ft.Column([
                ft.Text("Optical Strain Tracker", theme_style=ft.TextThemeStyle.HEADLINE_MEDIUM,
                        weight=ft.FontWeight.W_800),
                ft.Text("Strain, Poisson's ratio and strain maps from specimen image sequences.",
                        theme_style=ft.TextThemeStyle.BODY_MEDIUM, color=ft.Colors.ON_SURFACE_VARIANT),
            ], spacing=2, expand=True),
            self.theme_button,
        ], vertical_alignment=ft.CrossAxisAlignment.START)

    def _dataset_card(self) -> ft.Control:
        path_field = self._field("dataset_dir")
        path_field.input.hint_text = "Paste or browse to the folder with the images"
        path_field.input.on_submit = lambda e: self._refresh_dataset_status()
        path_field.input.on_blur = lambda e: self._refresh_dataset_status()
        browse = ft.FilledTonalButton("Browse", icon=ft.Icons.FOLDER_OPEN, on_click=self._browse,
                                      visible=not self.page.web)
        self.status_icon = ft.Icon(ft.Icons.INFO_OUTLINE, size=18)
        self.status_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_MEDIUM, expand=True)
        self.region_choice = ft.SegmentedButton(
            selected=[self.values["roi_mode"]], allow_empty_selection=False, allow_multiple_selection=False,
            segments=[ft.Segment(value="manual", label="Manual", icon=ft.Icons.HIGHLIGHT_ALT),
                      ft.Segment(value="auto", label="Automatic", icon=ft.Icons.AUTO_FIX_HIGH)],
            on_change=self._region_changed,
        )
        self.tune_button = ft.OutlinedButton(on_click=self._region_action)
        self._update_region_button()
        return section(
            "Dataset", ft.Icons.PHOTO_LIBRARY_OUTLINED,
            ft.Row([ft.Container(path_field.control, expand=True), browse],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            ft.Row([ft.Text("Region", weight=ft.FontWeight.W_600), self.region_choice,
                    info_icon(cfg.BY_KEY["roi_mode"].help)], spacing=10,
                   vertical_alignment=ft.CrossAxisAlignment.CENTER, wrap=True),
            ft.Row([self.status_icon, self.status_text, self.tune_button],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            subtitle="Results are saved in a 'results' folder inside it.",
        )

    @property
    def region_mode(self) -> str:
        return self.region_choice.selected[0] if self.region_choice.selected else "auto"

    def _update_region_button(self) -> None:
        if self.region_mode == "auto":
            self.tune_button.content = "Detect specimen"
            self.tune_button.icon = ft.Icons.AUTO_FIX_HIGH
            self.tune_button.tooltip = "Find the strip, its rotation and the 4 dots, and show a preview"
        else:
            self.tune_button.content = "Tune detection"
            self.tune_button.icon = ft.Icons.TUNE
            self.tune_button.tooltip = "Draw the region of interest and adjust dot detection"

    def _region_changed(self, _e) -> None:
        self._update_region_button()
        self._refresh_dataset_status()

    async def _region_action(self, _e=None) -> None:
        if self.region_mode == "auto":
            await self._detect_specimen()
        else:
            await self._open_tuner()

    def _method_card(self) -> ft.Control:
        field = self._field("tracker_mode", on_change=self._method_changed)
        self.method_hint = ft.Text(METHOD_HINTS[self.values["tracker_mode"]],
                                   theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)
        return section("Tracking method", ft.Icons.TRACK_CHANGES, field.control, self.method_hint)

    def _plots_card(self) -> ft.Control:
        self.plot_chips = {}
        for key, _icon in PLOT_KEYS:
            setting = cfg.BY_KEY[key]
            self.plot_chips[key] = chip(setting.label, bool(self.values[key]), self._plots_changed, setting.help)
        self.component_chips = {
            key: chip(label, key in self.values["contour_components"], self._components_changed)
            for key, label in cfg.CONTOUR_COMPONENTS
        }
        interval = self._field("contour_interval")
        self.contour_panel = ft.Container(
            visible=bool(self.values["plot_contours"]),
            padding=ft.Padding.all(16), border_radius=20, bgcolor=ft.Colors.SURFACE_CONTAINER,
            content=ft.Column(spacing=12, controls=[
                ft.Row([ft.Text("Contour maps", weight=ft.FontWeight.W_600),
                        info_icon(cfg.BY_KEY["contour_components"].help)], spacing=6),
                ft.Row(list(self.component_chips.values()), wrap=True, spacing=8, run_spacing=8),
                ft.Container(interval.control, width=300),
            ]),
        )
        return section("What to plot", ft.Icons.INSIGHTS,
                       ft.Row(list(self.plot_chips.values()), wrap=True, spacing=8, run_spacing=8),
                       self.contour_panel)

    def _settings_card(self) -> ft.Control:
        basic = self._grid(["frame_step", "max_frames", "smoothing_window"])
        groups = []
        for group, title in cfg.GROUPS.items():
            if group == "basic":
                continue
            keys = [s.key for s in cfg.SETTINGS if s.group == group]
            groups += [ft.Text(title, theme_style=ft.TextThemeStyle.LABEL_LARGE, color=ft.Colors.PRIMARY),
                       self._grid(keys)]
        reset = ft.TextButton("Reset all to defaults", icon=ft.Icons.RESTART_ALT, on_click=self._reset)
        advanced = ft.ExpansionTile(
            title="Advanced settings",
            subtitle=ft.Text("Defaults work for most datasets", theme_style=ft.TextThemeStyle.BODY_SMALL),
            shape=ft.RoundedRectangleBorder(radius=20), collapsed_shape=ft.RoundedRectangleBorder(radius=20),
            controls_padding=ft.Padding.only(left=8, right=8, bottom=12),
            controls=[ft.Column(groups + [reset], spacing=14)],
        )
        return section("Settings", ft.Icons.SETTINGS, basic, advanced,
                       subtitle="Every value has a sensible default - just press Run if unsure.")

    def _run_card(self) -> ft.Control:
        self.run_button = ft.FilledButton(
            "Run analysis", icon=ft.Icons.PLAY_ARROW_ROUNDED, on_click=self._run, height=56,
            style=ft.ButtonStyle(shape=ft.StadiumBorder(), padding=ft.Padding.symmetric(horizontal=28),
                                 text_style=ft.TextStyle(size=16, weight=ft.FontWeight.W_700)),
        )
        self.cancel_button = ft.OutlinedButton("Cancel", icon=ft.Icons.STOP_ROUNDED, on_click=self._cancel,
                                               visible=False, height=56,
                                               style=ft.ButtonStyle(shape=ft.StadiumBorder()))
        self.progress_bar = ft.ProgressBar(value=0, bar_height=8, border_radius=8, visible=False)
        self.progress_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)
        return ft.Container(
            padding=ft.Padding.all(20), border_radius=CARD_RADIUS, bgcolor=ft.Colors.SURFACE_CONTAINER,
            content=ft.Column([
                ft.Row([self.run_button, self.cancel_button], spacing=12),
                self.progress_bar, self.progress_text,
            ], spacing=12),
        )

    def _results_card(self) -> ft.Control:
        self.poisson_value = ft.Text("", theme_style=ft.TextThemeStyle.DISPLAY_SMALL, weight=ft.FontWeight.W_800,
                                     color=ft.Colors.PRIMARY)
        self.poisson_caption = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)
        self.result_files = ft.Text("", theme_style=ft.TextThemeStyle.BODY_MEDIUM)
        self.notes_column = ft.Column(spacing=6)
        self.preview = ft.Container(border_radius=16, clip_behavior=ft.ClipBehavior.ANTI_ALIAS)
        self.open_folder_button = ft.FilledTonalButton("Open results folder", icon=ft.Icons.FOLDER_OPEN,
                                                       on_click=self._open_results)
        self.results = section(
            "Results", ft.Icons.AUTO_GRAPH,
            ft.Row([ft.Column([ft.Text("Poisson's ratio", theme_style=ft.TextThemeStyle.LABEL_LARGE),
                               self.poisson_value, self.poisson_caption], spacing=0, expand=True),
                    self.open_folder_button], vertical_alignment=ft.CrossAxisAlignment.START),
            self.result_files, self.notes_column, self.preview,
        )
        self.results.visible = False
        self.last_output: RunOutput | None = None
        return self.results

    def _log_card(self) -> ft.Control:
        self.log_view = ft.ListView(height=220, spacing=2, auto_scroll=True)
        return ft.ExpansionTile(
            title="Log", leading=ft.Icon(ft.Icons.TERMINAL_ROUNDED),
            shape=ft.RoundedRectangleBorder(radius=20), collapsed_shape=ft.RoundedRectangleBorder(radius=20),
            bgcolor=ft.Colors.SURFACE_CONTAINER_LOW, collapsed_bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
            controls_padding=ft.Padding.all(12), controls=[self.log_view],
        )

    # ------------------------------------------------------------------ events
    def _toggle_theme(self, _e) -> None:
        dark = self.page.theme_mode != ft.ThemeMode.DARK
        self.page.theme_mode = ft.ThemeMode.DARK if dark else ft.ThemeMode.LIGHT
        self.theme_button.icon = ft.Icons.LIGHT_MODE if dark else ft.Icons.DARK_MODE
        self.page.update()

    def _method_changed(self) -> None:
        self.method_hint.value = METHOD_HINTS.get(self.fields["tracker_mode"].raw, "")
        self.method_hint.update()

    def _plots_changed(self, _e) -> None:
        self.contour_panel.visible = bool(self.plot_chips["plot_contours"].selected)
        self.page.update()

    def _components_changed(self, _e) -> None:
        if not any(c.selected for c in self.component_chips.values()):
            self.component_chips["eyy"].selected = True   # always keep at least one map
            self.page.update()

    async def _browse(self, _e) -> None:
        start = self.fields["dataset_dir"].raw or None
        folder = await self.picker.get_directory_path(dialog_title="Choose the dataset folder",
                                                      initial_directory=start)
        if folder:
            self.fields["dataset_dir"].set(folder)
            self._refresh_dataset_status()

    def _refresh_dataset_status(self) -> None:
        folder = (self.fields["dataset_dir"].raw or "").strip().strip('"')
        ok_colour, warn_colour = ft.Colors.GREEN, ft.Colors.AMBER
        self.tune_button.disabled = True
        if not folder:
            self.status_icon.icon, self.status_icon.color = ft.Icons.INFO_OUTLINE, ft.Colors.ON_SURFACE_VARIANT
            self.status_text.value = "Choose a dataset folder to begin."
        else:
            try:
                dataset = load_dataset(folder, self.values)
                self.tune_button.disabled = False
                self.status_text.value = describe(dataset)
                saved_mode = dataset.tuning.get("roi_mode")
                if dataset.is_tuned and saved_mode:
                    self.status_text.value += f" ({'automatic' if saved_mode == 'auto' else 'manual'})"
                if self.region_mode == "auto" and saved_mode != "auto":
                    self.status_icon.icon, self.status_icon.color = ft.Icons.INFO_OUTLINE, ft.Colors.PRIMARY
                    self.status_text.value += " - the specimen will be detected when you run"
                elif dataset.is_tuned:
                    self.status_icon.icon, self.status_icon.color = ft.Icons.CHECK_CIRCLE, ok_colour
                else:
                    self.status_icon.icon, self.status_icon.color = ft.Icons.WARNING_AMBER_ROUNDED, warn_colour
                    self.status_text.value += " - open the tuner before running"
            except (FileNotFoundError, OSError) as exc:
                self.status_icon.icon, self.status_icon.color = ft.Icons.WARNING_AMBER_ROUNDED, ft.Colors.ERROR
                self.status_text.value = str(exc)
        self.page.update()

    async def _open_tuner(self, _e=None) -> None:
        folder = (self.fields["dataset_dir"].raw or "").strip()
        if not folder:
            return
        self._toast("Tuning window opened. Press S there to save, Q to close.")
        self.tune_button.disabled = True
        self.page.update()
        command = [sys.executable, "-m", "strain_tracker.tuner", folder]
        result = await asyncio.to_thread(subprocess.run, command, cwd=PROJECT_ROOT,
                                         capture_output=True, text=True)
        if result.returncode == 3:
            self._toast("The tuning window could not open: " + result.stdout.strip().splitlines()[0], error=True)
        elif result.returncode == 0:
            self._toast("Tuning saved.")
        self._refresh_dataset_status()

    async def _detect_specimen(self) -> bool:
        """Detect automatically, show the preview, save on 'Use this'. Returns True if accepted."""
        folder = (self.fields["dataset_dir"].raw or "").strip()
        try:
            dataset = load_dataset(folder, self.values)
        except (FileNotFoundError, OSError) as exc:
            self._toast(str(exc), error=True)
            return False
        self._toast("Looking for the specimen...")
        gray = await asyncio.to_thread(cv2.imread, str(dataset.images[0]), cv2.IMREAD_GRAYSCALE)
        try:
            result: AutoResult = await asyncio.to_thread(auto_detect, gray, float(self.values["edge_min_contrast"]))
        except ValueError as exc:
            self._toast(str(exc), error=True)
            return False

        answer: asyncio.Future = asyncio.get_running_loop().create_future()

        def choose(value):
            def handler(_e):
                if not answer.done():
                    answer.set_result(value)
                self.page.pop_dialog()
            return handler

        rotation = result.tuning["rotation"]
        dialog = ft.AlertDialog(
            modal=True,
            title=ft.Text("Is this the specimen?"),
            content=ft.Column(tight=True, spacing=10, controls=[
                ft.Text(f"Green: strip edges · Blue: analysed region · Red: the 4 dots. "
                        f"Rotation {rotation:+.2f}°.", theme_style=ft.TextThemeStyle.BODY_SMALL),
                ft.Row([ft.Container(ft.Image(src=render_preview(result, 520), fit=ft.BoxFit.CONTAIN, height=440),
                                     border_radius=12, clip_behavior=ft.ClipBehavior.ANTI_ALIAS)],
                       alignment=ft.MainAxisAlignment.CENTER),
            ]),
            actions=[ft.TextButton("Cancel", on_click=choose("cancel")),
                     ft.OutlinedButton("Switch to manual", on_click=choose("manual")),
                     ft.FilledButton("Use this", on_click=choose("accept"))],
        )
        self.page.show_dialog(dialog)
        choice = await answer
        if choice == "accept":
            save_tuning(dataset.folder, result.tuning)
            self._toast("Specimen detection saved.")
            self._refresh_dataset_status()
            return True
        if choice == "manual":
            self.region_choice.selected = ["manual"]
            self._update_region_button()
            self.page.update()
            await self._open_tuner()
        return False

    def _reset(self, _e) -> None:
        keep_folder = self.fields["dataset_dir"].raw
        self.values = cfg.defaults()
        self.values["dataset_dir"] = keep_folder
        for key, field in self.fields.items():
            field.set(self.values[key])
        for key, c in self.plot_chips.items():
            c.selected = bool(self.values[key])
        for key, c in self.component_chips.items():
            c.selected = key in self.values["contour_components"]
        self.contour_panel.visible = bool(self.values["plot_contours"])
        self.method_hint.value = METHOD_HINTS[self.values["tracker_mode"]]
        self.region_choice.selected = [self.values["roi_mode"]]
        self._update_region_button()
        self._toast("All settings reset to their defaults.")
        self.page.update()

    def _collect(self) -> dict | None:
        raw = {key: field.raw for key, field in self.fields.items()}
        raw["roi_mode"] = self.region_mode
        raw.update({key: c.selected for key, c in self.plot_chips.items()})
        raw["contour_components"] = [k for k, c in self.component_chips.items() if c.selected]
        bad = False
        for key, field in self.fields.items():
            try:
                cfg.coerce(field.setting, raw[key])
            except ValueError as exc:
                field.show_error(str(exc).split(": ", 1)[-1])
                bad = True
        values, errors = cfg.validate(raw)
        if bad or errors:
            self.page.update()
            self._toast(errors[0] if errors else "Please fix the highlighted values.", error=True)
            return None
        return values

    async def _run(self, _e) -> None:
        values = self._collect()
        if values is None or self.running:
            return
        if not any(values[k] for k, _ in PLOT_KEYS):
            self._toast("Pick at least one thing to plot.", error=True)
            return
        try:
            dataset = load_dataset(values["dataset_dir"], values)
        except (FileNotFoundError, OSError) as exc:
            self._toast(str(exc), error=True)
            return
        if values["roi_mode"] == "auto":
            if needs_detection(dataset, values) and not await self._detect_specimen():
                return
        elif not dataset.is_tuned:
            self._ask_to_tune()
            return

        self.values = values
        cfg.save(values)
        self._set_running(True)
        poller = asyncio.create_task(self._poll())
        started = time.monotonic()
        output, error = None, None
        try:
            output = await asyncio.to_thread(run_analysis, values, self._on_progress, self.stop_event.is_set)
        except Cancelled:
            error = "Run cancelled."
        except TrackingError as exc:
            error = str(exc)
        except Exception as exc:  # show anything unexpected instead of failing silently
            log.exception("Run failed")
            error = f"Something went wrong: {exc}"
        finally:
            self._set_running(False)
            poller.cancel()
            self._drain_log()

        if error:
            self.progress_text.value = error
            self._toast(error, error=True)
        else:
            self.progress_text.value = f"Finished in {time.monotonic() - started:.0f} s."
            self._show_results(output)
        self.page.update()

    def _ask_to_tune(self) -> None:
        dialog = ft.AlertDialog(
            title=ft.Text("Tuning needed"),
            content=ft.Text("This dataset has no saved region of interest yet. Open the tuner, draw a box "
                            "around the 4 dots, then press S to save."),
            actions=[ft.TextButton("Not now", on_click=lambda e: self.page.pop_dialog()),
                     ft.FilledButton("Open tuner", on_click=self._tune_from_dialog)],
        )
        self.page.show_dialog(dialog)

    async def _tune_from_dialog(self, _e) -> None:
        self.page.pop_dialog()
        await self._open_tuner()

    def _cancel(self, _e) -> None:
        self.stop_event.set()
        self.progress_text.value = "Stopping..."
        self.page.update()

    def _on_progress(self, done: int, total: int) -> None:   # called from the worker thread
        self.progress = (done, total)

    async def _poll(self) -> None:
        start = time.monotonic()
        while True:
            done, total = self.progress
            if total:
                self.progress_bar.value = done / total
                self.progress_text.value = (f"Frame {done:,} of {total:,} · "
                                            f"{time.monotonic() - start:.0f} s elapsed")
            else:
                self.progress_text.value = "Preparing..."
            self._drain_log()
            self.page.update()
            await asyncio.sleep(0.3)

    def _drain_log(self) -> None:
        for line in self.log_buffer.drain():
            self.log_view.controls.append(ft.Text(line, font_family="monospace", size=12, selectable=True))
        overflow = len(self.log_view.controls) - 600
        if overflow > 0:
            del self.log_view.controls[:overflow]

    def _set_running(self, running: bool) -> None:
        self.running = running
        self.stop_event.clear()
        self.progress = (0, 0)
        self.run_button.disabled = running
        self.cancel_button.visible = running
        self.progress_bar.visible = running
        self.progress_bar.value = 0
        if running:
            self.results.visible = False
        self.page.update()

    def _show_results(self, output: RunOutput) -> None:
        self.last_output = output
        fit = output.poisson
        if fit is not None:
            self.poisson_value.value = f"ν = {fit.ratio:.3f}"
            self.poisson_caption.value = f"R² = {fit.r_squared:.3f} over {fit.points:,} frames"
        else:
            self.poisson_value.value = "—"
            self.poisson_caption.value = "Not enough data for a fit"
        files = [f"Saved in: {output.output_dir}"]
        if output.contour_plots:
            files.append(f"{len(output.contour_plots)} contour map(s) in "
                         f"{output.contour_plots[0].parent.name}")
        self.result_files.value = "\n".join(files)
        self.notes_column.controls = [
            ft.Row([ft.Icon(ft.Icons.WARNING_AMBER_ROUNDED if "WARNING" in n or "disagree" in n
                            else ft.Icons.INFO_OUTLINE, size=16, color=ft.Colors.ON_SURFACE_VARIANT),
                    ft.Text(n, theme_style=ft.TextThemeStyle.BODY_SMALL, expand=True)],
                   vertical_alignment=ft.CrossAxisAlignment.START)
            for n in output.notes
        ]
        image = output.summary_plot or (output.contour_plots[0] if output.contour_plots else None)
        self.preview.content = ft.Image(src=image.read_bytes(), fit=ft.BoxFit.CONTAIN) if image else None
        self.results.visible = True
        self._toast("Analysis finished.")

    def _open_results(self, _e) -> None:
        if self.last_output:
            open_path(self.last_output.output_dir)

    def _toast(self, message: str, error: bool = False) -> None:
        self.page.show_dialog(ft.SnackBar(
            ft.Text(message, color=ft.Colors.ON_ERROR_CONTAINER if error else None),
            bgcolor=ft.Colors.ERROR_CONTAINER if error else None,
            behavior=ft.SnackBarBehavior.FLOATING, show_close_icon=True,
            shape=ft.RoundedRectangleBorder(radius=14),
        ))


def launch(view=None, port: int = 0) -> None:
    def main(page: ft.Page) -> None:
        StrainApp(page).build()

    kwargs = {"view": view} if view is not None else {}
    ft.run(main, port=port, **kwargs)
