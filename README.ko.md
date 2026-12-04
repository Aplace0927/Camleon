<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="Camleon" width="420">
  </picture>
</p>

<h1 align="center">Camleon</h1>

<p align="center">IDA Pro와 Hex-Rays에서 읽기 쉬운 OCaml 5 네이티브 바이너리</p>

<p align="center">
  <a href="https://camleon.apla.ce.it/ko/"><img alt="문서" src="https://img.shields.io/badge/docs-camleon.apla.ce.it-EC6813"></a>
  <img alt="OCaml 5.0–5.5" src="https://img.shields.io/badge/OCaml-5.0%E2%80%935.5-EC6813">
  <img alt="IDA 9.0+" src="https://img.shields.io/badge/IDA-9.0%2B-1F1F1F">
  <img alt="x86-64" src="https://img.shields.io/badge/arch-x86--64-555555">
  <img alt="MIT" src="https://img.shields.io/badge/license-MIT-555555">
</p>

<p align="center"><a href="README.md">English</a> | 한국어</p>

Camleon은 **OCaml 5 네이티브(ocamlopt, x86-64)** 바이너리를 읽기 쉽게 만들어 주는 IDA
플러그인(IDAPython)입니다. OCaml 힙과 정적 데이터를 구조체로 타이핑하고, 클로저와 커링을
이해하며, 일급 함수 세계에 맞는 함수 프로토타입을 복원하고, 프로그램을 컴파일 유닛으로
나누고, 디컴파일러 출력에서 GC/런타임 노이즈를 걷어 냅니다.

<p align="center">
  <a href="https://camleon.apla.ce.it/ko/docs/examples/s02_closures.html#fn-13-compose_324">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/example-compose-dark.png">
      <img src="assets/example-compose-light.png" alt="OCaml compose 함수 비교: 순정 Hex-Rays 디컴파일 출력 vs Camleon 출력" width="820">
    </picture>
  </a>
</p>
<p align="center">
  <sub><code>s02_closures.ml</code> 실제 출력 (OCaml 5.4.0, stripped) — <a href="https://camleon.apla.ce.it/ko/docs/examples/s02_closures.html#fn-13-compose_324">예시 보기</a> · <a href="https://camleon.apla.ce.it/ko/docs/examples.html">더 많은 예시</a></sub>
</p>

## 설치

```sh
hcli plugin install Camleon
```

요구 사항과 초기 실행 절차는 [빠른 시작](https://camleon.apla.ce.it/ko/#start)을 참고하세요.

## 문서

전체 문서, 전후 비교 예시, 벤치마크는 **[camleon.apla.ce.it/ko](https://camleon.apla.ce.it/ko/)**에서 확인할 수 있습니다.

- **개요**: [기능](https://camleon.apla.ce.it/ko/#features) · [빠른 시작](https://camleon.apla.ce.it/ko/#start) · [한계](https://camleon.apla.ce.it/ko/#limits)
- **레퍼런스** ([문서 목차](https://camleon.apla.ce.it/ko/docs/)): [Panel](https://camleon.apla.ce.it/ko/docs/panel.html) · [Identify](https://camleon.apla.ce.it/ko/docs/identify.html) · [Views](https://camleon.apla.ce.it/ko/docs/views.html) · [Program](https://camleon.apla.ce.it/ko/docs/program.html) · [Annotate](https://camleon.apla.ce.it/ko/docs/annotate.html) · [의사코드 상호작용](https://camleon.apla.ce.it/ko/docs/interactions.html)
- **가이드**: [주요 작업 흐름](https://camleon.apla.ce.it/ko/docs/workflows.html) · [FAQ 및 문제 해결](https://camleon.apla.ce.it/ko/docs/faq.html) · [개념과 표기법](https://camleon.apla.ce.it/ko/docs/concepts.html)
- **평가**: [벤치마크](https://camleon.apla.ce.it/ko/docs/benchmark.html) · [샘플 · 벤치마크 코드 비교 (OCaml 5.4.0)](https://camleon.apla.ce.it/ko/docs/examples.html)

## 라이선스

MIT, [LICENSE](LICENSE) 참고.
