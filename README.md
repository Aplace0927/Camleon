<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="Camleon" width="420">
  </picture>
</p>

<h1 align="center">Camleon</h1>

<p align="center">Readable OCaml 5 native binaries in IDA Pro and Hex-Rays</p>

<p align="center">
  <a href="https://camleon.apla.ce.it/"><img alt="Docs" src="https://img.shields.io/badge/docs-camleon.apla.ce.it-EC6813"></a>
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

<p align="center">
  <a href="https://camleon.apla.ce.it/docs/examples/s02_closures.html#fn-13-compose_324">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/example-compose-dark.png">
      <img src="assets/example-compose-light.png" alt="Comparison of OCaml compose function: stock Hex-Rays decompilation vs Camleon output" width="820">
    </picture>
  </a>
</p>
<p align="center">
  <sub>Real output on <code>s02_closures.ml</code> (OCaml 5.4.0, stripped) — <a href="https://camleon.apla.ce.it/docs/examples/s02_closures.html#fn-13-compose_324">view example</a> · <a href="https://camleon.apla.ce.it/docs/examples.html">more examples</a></sub>
</p>

## Install

```sh
hcli plugin install Camleon
```

See the [Quick start](https://camleon.apla.ce.it/#start) for requirements and first-run instructions.

## Documentation

Full documentation, before/after examples, and benchmarks are available at **[camleon.apla.ce.it](https://camleon.apla.ce.it/)**.

- **Overview**: [Features](https://camleon.apla.ce.it/#features) · [Quick start](https://camleon.apla.ce.it/#start) · [Limitations](https://camleon.apla.ce.it/#limits)
- **Reference** ([docs index](https://camleon.apla.ce.it/docs/)): [Panel](https://camleon.apla.ce.it/docs/panel.html) · [Identify](https://camleon.apla.ce.it/docs/identify.html) · [Views](https://camleon.apla.ce.it/docs/views.html) · [Program](https://camleon.apla.ce.it/docs/program.html) · [Annotate](https://camleon.apla.ce.it/docs/annotate.html) · [Pseudocode interactions](https://camleon.apla.ce.it/docs/interactions.html)
- **Guides**: [Typical workflows](https://camleon.apla.ce.it/docs/workflows.html) · [FAQ & troubleshooting](https://camleon.apla.ce.it/docs/faq.html) · [Concepts & notation](https://camleon.apla.ce.it/docs/concepts.html)
- **Evaluation**: [Benchmarks](https://camleon.apla.ce.it/docs/benchmark.html) · [Sample & benchmark gallery (OCaml 5.4.0)](https://camleon.apla.ce.it/docs/examples.html)

## License

MIT, see [LICENSE](LICENSE).
