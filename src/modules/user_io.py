from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence
from functools import reduce
from operator import or_

import ida_kernwin
import ida_pro

from src.ida import log

@dataclass(slots=True)
class InputSpec(ABC):
    key: str
    label: str

    @abstractmethod
    def build_ui(self, **kwargs) -> ida_kernwin.Form.Control:  # Builds ida_kernwin.Form.Control
        raise NotImplementedError
    
    @abstractmethod
    def build_fmt(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def parse_response(self, value: Any) -> Any:
        raise NotImplementedError

@dataclass(slots=True)
class WarningSpec:
    key: str
    message: str

@dataclass(slots=True)
class NumberInputSpec(InputSpec):
    default: int = 0
    
    # https://python.docs.hex-rays.com/ida_kernwin/index.html#ida_kernwin.Form.NumericInput
    width: int = 50 
    swidth: int = 10

    fmt: str = ida_kernwin.Form.FT_INT64

    def build_ui(self, **kwargs) -> ida_kernwin.Form.NumericInput:
        return ida_kernwin.Form.NumericInput(value=self.default, width=self.width, swidth=self.swidth, **kwargs)

    def build_fmt(self) -> str:
        return f"<{self.label}:{self.fmt}:{self.width}:{self.swidth}:{{{self.key}}}>"

    def parse_response(self, value: Any) -> int | None:
        if isinstance(value, int):
            return value
        if value is None:
            return None
        try:
            return int(value)
        except Exception:
            return None

@dataclass(slots=True)
class StringInputSpec(InputSpec):
    default: str | None = None

    # https://python.docs.hex-rays.com/ida_kernwin/index.html#ida_kernwin.Form.StringInput
    width: int = ida_pro.MAXSTR
    swidth: int = 40

    def build_ui(self, **kwargs) -> ida_kernwin.Form.StringInput:
        return ida_kernwin.Form.StringInput(value=self.default, width=self.width, swidth=self.swidth, **kwargs)

    def build_fmt(self) -> str:
        return f"<{self.label}:{ida_kernwin.Form.FT_ASCII}:{self.width}:{self.swidth}:{{{self.key}}}>"

    def parse_response(self, value: Any) -> str | None:
        if isinstance(value, str):
            return value
        if value is None:
            return None
        return str(value)

@dataclass(slots=True)
class MultilineInputSpec(InputSpec):
    default: str | None = None

    # https://python.docs.hex-rays.com/ida_kernwin/index.html#ida_kernwin.Form.MultiLineTextControl
    width: int = 50
    swidth: int = 50

    def build_ui(self, **kwargs) -> ida_kernwin.Form.MultiLineTextControl:
        return ida_kernwin.Form.MultiLineTextControl(text=self.default, width=self.width, swidth=self.swidth, **kwargs)

    def build_fmt(self) -> str:
        return f"<{self.label}:{ida_kernwin.Form.FT_MULTI_LINE_TEXT}:{self.width}:{self.swidth}:{{{self.key}}}>"

    def parse_response(self, value: Any) -> str | None:
        if isinstance(value, str):
            return value
        if value is None:
            return None
        return str(value)

@dataclass(slots=True)
class RadioChoiceSpec(InputSpec):
    options: Sequence[str]
    default_index: int | None = None
    
    def build_ui(self, **kwargs) -> ida_kernwin.Form.RadGroupControl:
        normalized_options = _normalize_options(self.options)

        # No default option given
        if self.default_index is None:
            return ida_kernwin.Form.RadGroupControl(normalized_options, **kwargs)
        
        # Default option provided
        return ida_kernwin.Form.RadGroupControl(normalized_options, value=self.default_index, **kwargs)


    def build_fmt(self) -> str:
        lines: list[str] = [f"{self.label}:"]
        for i, opt_label in enumerate(self.options):
            if i == len(self.options) - 1:
                lines.append(f"<{opt_label}:{ida_kernwin.Form.FT_RADGRP}>{{{self.key}}}>")
            else:
                lines.append(f"<{opt_label}:{ida_kernwin.Form.FT_RADGRP}>")
        return "\n".join(lines)

    def parse_response(self, value: Any) -> str | None:
        # If numeric index provided, return corresponding option
        if isinstance(value, int) and 0 <= value < len(self.options):
            return self.options[value]
        # If a string label is provided and matches an option, return it
        if isinstance(value, str):
            normalized = _normalize_options(self.options)
            if value in normalized:
                return value
            # Some controls may return the label with extra formatting; try to match by equality
            for opt in normalized:
                if opt == value:
                    return opt
        return None

@dataclass(slots=True)
class MultiChoiceSpec(InputSpec):
    options: Sequence[str]
    default_index: tuple[int, ...] = ()

    def build_ui(self, **kwargs) -> ida_kernwin.Form.ChkGroupControl:
        normalized_options = _normalize_options(self.options)
        
        # No default option given
        if len(self.default_index) == 0:
            return ida_kernwin.Form.ChkGroupControl(normalized_options, **kwargs)
    
        # Default option provided
        return ida_kernwin.Form.ChkGroupControl(normalized_options, value=_indexes_to_bitmask(self.default_index), **kwargs)

    def build_fmt(self) -> str:
        lines: list[str] = [f"{self.label}:"]
        for i, opt_label in enumerate(self.options):
            if i == len(self.options) - 1:
                lines.append(f"<{opt_label}:{ida_kernwin.Form.FT_CHKGRP}>{{{self.key}}}>")
            else:
                lines.append(f"<{opt_label}:{ida_kernwin.Form.FT_CHKGRP}>")
        return "\n".join(lines)

    def parse_response(self, value: Any) -> tuple[str, ...]:
        # If the control returns a bitmask integer, convert to option tuples
        if isinstance(value, int):
            idxs = _bitmask_to_indexes(value, len(self.options))
            return tuple(self.options[i] for i in idxs)
        # If control returned a sequence, normalize to tuple of strings
        if isinstance(value, (list, tuple)):
            return tuple(str(v) for v in value)
        # Otherwise return empty tuple
        return tuple()

class FormResult(Enum):
    CANCELLED = 0
    SUCCESS = 1
    ERROR = 2

def _normalize_options(options: Sequence[str]) -> tuple[str, ...]:
    return tuple(str(option) for option in options)

def _indexes_to_bitmask(indexes: Sequence[int]) -> int:
    return reduce(or_, (1 << index for index in indexes if index >= 0), 0)

def _bitmask_to_indexes(bitmask: int, size: int) -> tuple[int, ...]:
    return tuple(index for index in range(size) if bitmask & (1 << index))

@dataclass(slots=True)
class UserModal:
    title: str = "Camleon"
    message: str = ""
    fields: list[InputSpec] = field(default_factory=list)

    def add_field(self, field_spec: InputSpec) -> UserModal:
        self.fields.append(field_spec)
        return self

    def _build_form_template(self) -> tuple[str, dict[str, ida_kernwin.Form.Control]]:
        lines: list[str] = ["STARTITEM 0", "BUTTON YES* OK", "BUTTON CANCEL Cancel"]
        lines.append(self.title) 
        
        controls: dict[str, ida_kernwin.Form.Control] = {}

        for line in str(self.message).splitlines():
            if line.strip():
                lines.append(line.strip())

        for field_spec in self.fields:
            control, fmt = field_spec.build_ui(), field_spec.build_fmt()
            if control is not None:
                controls[field_spec.key] = control
                lines.append(fmt)

        return "\n".join(lines), controls

    def run(self) -> tuple[FormResult, dict[str, Any]]:
        if not self.fields and not self.message:
            log.error("UserModal has no fields or message")
            return (FormResult.ERROR, {})

        return self._run_form()

    def _run_form(self) -> tuple[FormResult, dict[str, Any]]:
        form: ida_kernwin.Form | None = None
        try:
            template, controls = self._build_form_template()
            form = ida_kernwin.Form(template, controls) 
            form.Compile()
            if form.Execute() == 0: # Cancelled
                log.info("user cancelled the input form")
                return (FormResult.CANCELLED, {})

            result: dict[str, Any] = {}
            for field in self.fields:
                if field.key not in controls:
                    log.error(f"no control found for field key '{field.key}'")
                    return (FormResult.ERROR, {})

                control = form[field.key]
                if control is None:
                    log.error(f"control for field key '{field.key}' is None")
                    return (FormResult.ERROR, {})

                value: InputSpec = control.value
                parsed = field.parse_response(value)
                
                if parsed is not None:
                    result[field.key] = parsed

            return (FormResult.SUCCESS, result)
        except Exception as e:
            log.error(f"error occurred while running form: {e}")
            return (FormResult.ERROR, {})
        finally:
            if form is not None:
                form.Free()

#### Example usage ####
"""
def __example() -> str | None:
    # Test modal with various input types, but
    modal = UserModal(title="Camleon", message="Enter the symbol name")
    modal.add_field(StringInputSpec(key="Value", label="Symbol name"))
    modal.add_field(NumberInputSpec(key="Addr", label="Symbol address"))
    modal.add_field(MultilineInputSpec(key="Comment", label="Symbol comment"))
    modal.add_field(RadioChoiceSpec(key="Type", label="Symbol type", options=["Radio A", "Radio B", "Radio C"], default_index=0))
    modal.add_field(MultiChoiceSpec(key="Options", label="Options", options=["Chk A", "Chk B", "Chk C"], default_index=[0, 2]))
    result = modal.run()
    if result is None:
        return None

    return result.get("Value")
"""