<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="Camleon" width="420">
  </picture>
</p>

<h1 align="center">Camleon</h1>

<p align="center">Readable OCaml 5 native binaries in IDA Pro and Hex-Rays</p>

<p align="center">
  <img alt="OCaml 5.0–5.5" src="https://img.shields.io/badge/OCaml-5.0%E2%80%935.5-EC6813">
  <img alt="IDA 9.0+" src="https://img.shields.io/badge/IDA-9.0%2B-1F1F1F">
  <img alt="x86-64" src="https://img.shields.io/badge/arch-x86--64-555555">
  <img alt="MIT" src="https://img.shields.io/badge/license-MIT-555555">
</p>

<p align="center">English | <a href="README.ko.md">한국어</a></p>

Camleon is an IDA plugin (IDAPython) that makes **OCaml 5 native (ocamlopt, x86-64)** binaries
readable. It types OCaml heap and static data as structs, understands closures and currying,
recovers function prototypes for a first-class-function world, splits the program into
compilation units, and removes GC/runtime noise from the decompiler output.

## Supported targets

- OCaml **5.0 – 5.5**, `ocamlopt`, **x86-64**, classic and flambda; the compiler version is
  detected from the binary. Stripped binaries work (names come from frametables and the symbol
  table when present). OCaml 4.x and non-x86-64 targets are not supported.
- **IDA 9.0+**
- **Python >= 3.12**


## Quick start

1. Open an OCaml 5 binary and wait for IDA's auto-analysis to finish.
2. `Edit > Camleon > Identify > Identify All Units` (**Ctrl-Alt-Shift-I**). This finds the
   compilation units, types the static data, applies prototypes, annotates frametables and turns
   the exception, tag, field, match and C-call views on.
3. `Edit > Camleon > Views > Readable preset` (**Ctrl-Alt-Shift-R**) switches on every decompiler
   view at once (clean decompilation, OCaml ints, closure calls, ...).
4. Open pseudocode (F5) on a function of your program (`Program > Show User Functions` lists
   them). Each view can be toggled separately from `Views`, or from the **Camleon panel**
   (`Edit > Camleon > Camleon panel`), a dock with one checkbox per view, the detected OCaml
   version, the units and one-click buttons.

5. In the pseudocode, hover a constant, a `camlX.field`, an `APPLY` or a call for a hint (OCaml value,
   init-view line, closure arity, frametable record), double-click `APPLY` / `PARTIAL` / `STR8("..")`
   to jump to the code or string, and right-click for `Camleon: Show closure`, `Show block shape` and
   `Copy as OCaml`.

`Views > Plain Hex-Rays preset` switches everything off again.

## License

MIT, see [LICENSE](LICENSE).
