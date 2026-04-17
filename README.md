# Ollama Vision & Think TUI CLI

Ollama를 터미널에서 더 강력하게 사용할 수 있도록 도와주는 멀티모달 TUI(Terminal User Interface) 클라이언트입니다. 이미지 분석, 오디오 처리, 그리고 최신 추론 모델의 사고(Thinking) 과정을 미려하게 시각화합니다.

## ✨ 주요 특징

- **🖼️ 멀티모달 지원**: `/image` 커맨드로 이미지를, `/audio` 커맨드로 오디오 파일을 간편하게 첨부하여 분석할 수 있습니다.
- **🧠 Think 모드 시각화**: Gemma 4, DeepSeek-R1, QWQ 등 추론 모델의 사고 과정을 별도의 패널로 분리하여 깔끔하게 보여줍니다.
- **⌨️ 한글 입력 최적화**: 터미널 환경에서 한글 입력 시 발생하는 커서 위치 및 잔상 문제를 해결한 커스텀 Readline을 내장하고 있습니다.
- **🔒 스트리밍 입력 잠금**: AI가 응답을 생성하는 동안 터미널 에코를 일시 정지하여 불필요한 키 입력이 섞이는 것을 방지합니다.
- **🎨 Rich 인터페이스**: `rich` 라이브러리를 활용한 화려하고 직관적인 터미널 UI를 제공합니다.

## 🚀 시작하기

### 요구 사항

- Python 3.10+
- [Ollama](https://ollama.com/) 서버가 실행 중이어야 합니다.

### 설치

```bash
# 저장소 복제
git clone https://github.com/TechieQuokka/chat-cli-v1.git
cd chat-cli-v1

# 의존성 설치
pip install requests rich
```

### 실행 방법

```bash
# 설치된 모델 목록 및 멀티모달 지원 여부 확인
python ollama_vision.py list

# 대화 시작 (모델 선택 메뉴 표시)
python ollama_vision.py run

# 특정 모델로 즉시 시작
python ollama_vision.py run gemma4
```

## 🛠️ 슬래시 커맨드

채팅 창에서 아래 커맨드를 입력하여 기능을 제어할 수 있습니다.

| 커맨드 | 설명 |
| :--- | :--- |
| `/image <path>` | 이미지 파일 첨부 (jpg, png, gif, webp) |
| `/audio <path>` | 오디오 파일 첨부 (wav, mp3, flac 등) - 지원 모델 한정 |
| `/clear` | 대화 히스토리 및 첨부 파일 초기화 |
| `/media` | 현재 첨부된 미디어 상태 확인 |
| `/model` | 현재 세션에서 모델 재선택 |
| `/quit` | 프로그램 종료 |

## 📝 참고 사항

- **오디오 지원**: 현재 오디오 분석은 `gemma4` 등 일부 모델의 E2B/E4B 변형 모델에서만 작동합니다.
- **Ollama 버전**: 추론(Thinking) 프로세스 시각화를 제대로 활용하려면 Ollama 0.7.0 이상의 최신 버전 사용을 권장합니다.

## License

MIT License
