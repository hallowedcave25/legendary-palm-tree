"""Reusable building blocks for the settings window (Material 3 via Flet)."""

from __future__ import annotations

from typing import Any, Callable

import flet as ft

from ..settings import Setting

CARD_RADIUS = 28
FIELD_RADIUS = 14


def info_icon(text: str) -> ft.Icon:
    """Small 'i' that shows a short explanation on hover."""
    return ft.Icon(ft.Icons.INFO_OUTLINE, size=18, color=ft.Colors.ON_SURFACE_VARIANT, tooltip=text)


def section(title: str, icon, *controls: ft.Control, subtitle: str | None = None) -> ft.Container:
    """A rounded card with a tonal icon badge and a title."""
    badge = ft.Container(
        content=ft.Icon(icon, size=22, color=ft.Colors.ON_PRIMARY_CONTAINER),
        width=44, height=44, border_radius=14, bgcolor=ft.Colors.PRIMARY_CONTAINER,
        alignment=ft.Alignment.CENTER,
    )
    heading = [ft.Text(title, theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_700)]
    if subtitle:
        heading.append(ft.Text(subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL,
                               color=ft.Colors.ON_SURFACE_VARIANT))
    return ft.Container(
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
        border_radius=CARD_RADIUS,
        padding=ft.Padding.all(20),
        content=ft.Column(
            spacing=16,
            controls=[ft.Row([badge, ft.Column(heading, spacing=0, expand=True)], spacing=14), *controls],
        ),
    )


class SettingField:
    """One setting: the input control plus its info icon, with validation."""

    def __init__(self, setting: Setting, value: Any, on_change: Callable[[], None] | None = None):
        self.setting = setting
        self._on_change = on_change
        if setting.kind == "bool":
            self.input = ft.Switch(label=setting.label, value=bool(value), on_change=self._changed)
        elif setting.kind == "choice":
            self.input = ft.Dropdown(
                label=setting.label, value=value, dense=True, expand=True,
                border_radius=FIELD_RADIUS,
                options=[ft.DropdownOption(key=k, text=t) for k, t in setting.choices],
                on_select=self._changed,
            )
        else:
            numeric = setting.kind in ("int", "float")
            self.input = ft.TextField(
                label=setting.label, value=str(value), dense=True, expand=True,
                border_radius=FIELD_RADIUS,
                suffix=setting.unit or None,
                keyboard_type=ft.KeyboardType.NUMBER if numeric else ft.KeyboardType.TEXT,
                on_change=self._changed,
            )
        self.control = ft.Row([self.input, info_icon(setting.help)], spacing=6,
                              vertical_alignment=ft.CrossAxisAlignment.CENTER)

    def _changed(self, _event=None) -> None:
        if isinstance(self.input, ft.TextField) and self.input.error:
            self.input.error = None
            self.input.update()
        if self._on_change:
            self._on_change()

    @property
    def raw(self) -> Any:
        return self.input.value

    def set(self, value: Any) -> None:
        self.input.value = value if self.setting.kind in ("bool", "choice") else str(value)
        if isinstance(self.input, ft.TextField):
            self.input.error = None

    def show_error(self, message: str) -> None:
        if isinstance(self.input, ft.TextField):
            self.input.error = message


def chip(label: str, selected: bool, on_select: Callable, tooltip: str | None = None) -> ft.Chip:
    return ft.Chip(label=label, selected=selected, show_checkmark=True, on_select=on_select,
                   tooltip=tooltip, shape=ft.RoundedRectangleBorder(radius=12))
