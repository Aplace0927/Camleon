<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo-light.svg" alt="Camleon" width="420">
  </picture>
</p>

<h1 align="center">Camleon</h1>

<p align="center">IDA Pro와 Hex-Rays에서 읽기 쉬운 OCaml 5 네이티브 바이너리</p>

<p align="center">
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

## 지원 대상

- OCaml **5.0 – 5.5**, `ocamlopt`, **x86-64**, 클래식과 flambda 모두. 컴파일러 버전은 바이너리에서
  자동 감지합니다. 스트립된 바이너리도 동작합니다(이름은 프레임테이블과, 있다면 심볼 테이블에서
  얻습니다). OCaml 4.x와 x86-64가 아닌 대상은 지원하지 않습니다.
- **IDA 9.0+**
- **Python >= 3.12**

## 빠른 시작

1. OCaml 5 바이너리를 열고 IDA의 자동 분석이 끝날 때까지 기다립니다.
2. `Edit > Camleon > Identify > Identify All Units`(**Ctrl-Alt-Shift-I**)를 실행합니다.
   컴파일 유닛을 찾고, 정적 데이터에 타입을 지정하고, 프로토타입을 적용하고, 프레임테이블에
   주석을 달고, 예외·태그·필드·match·C 호출 뷰를 켭니다.
3. `Edit > Camleon > Views > Readable preset`(**Ctrl-Alt-Shift-R**)을 실행하면 모든 디컴파일러
   뷰(clean decompilation, OCaml int, 클로저 호출 등)가 한꺼번에 켜집니다.
4. 내 프로그램의 함수에서 의사코드(F5)를 엽니다(`Program > Show User Functions`가 함수 목록을
   보여 줍니다). 각 뷰는 `Views` 메뉴에서, 또는 **Camleon panel**(`Edit > Camleon > Camleon
   panel`)에서 따로 켜고 끌 수 있습니다. 패널은 뷰마다 체크박스 하나, 감지된 OCaml 버전, 유닛,
   원클릭 버튼을 가진 도크입니다.

5. 의사코드에서 상수, `camlX.field`, `APPLY`, 호출 위에 마우스를 올리면 힌트(OCaml 값, init view 줄,
   클로저 arity, frametable 기록)가 나타납니다. `APPLY` / `PARTIAL` / `STR8("..")`를 더블클릭하면 코드나
   문자열로 점프하고, 오른쪽 클릭하면 `Camleon: Show closure`, `Show block shape`, `Copy as OCaml`을
   쓸 수 있습니다.

`Views > Plain Hex-Rays preset`은 모든 뷰를 다시 끕니다.

## 라이선스

MIT, [LICENSE](LICENSE) 참고.
