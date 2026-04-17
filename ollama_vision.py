#!/usr/bin/env python3
"""
ollama_vision.py — Ollama 멀티모달 TUI CLI (Think 모드 지원)

사용법:
  python ollama_vision.py list          # 설치된 모델 목록 보기
  python ollama_vision.py run           # 모델 선택 후 채팅 시작
  python ollama_vision.py run <model>   # 모델 직접 지정 후 채팅 시작

채팅 중 슬래시 커맨드:
  /image <경로>   이미지 첨부 (jpg, png, gif, webp)
  /audio <경로>   오디오 첨부 (wav, mp3, flac) — E2B/E4B 모델 한정
  /clear          첨부 파일 + 대화 초기화
  /media          현재 첨부 상태 확인
  /model          모델 재선택
  /quit           종료

Think 모드:
  Gemma4 등 thinking 모델은 Ollama API의 think:true 파라미터로 활성화됩니다.
  message.thinking 필드 및 <think>...</think> 태그 모두 자동 감지·시각화합니다.

한글 입력:
  termios 기반 커스텀 readline으로 한글 2바이트 문자를 문자(char) 단위로
  올바르게 처리합니다. 백스페이스 시 찌꺼기가 남지 않습니다.

AI 응답 중 입력 잠금:
  스트리밍 수신 중에는 터미널 에코를 끄고 키 입력을 무시합니다.
  스트리밍 완료 후 자동으로 입력이 복원됩니다.
"""

import base64
import json
import os
import re
import signal
import sys
import termios
import tty
from pathlib import Path

import requests
from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

# ─── 설정 ────────────────────────────────────────────────────────────────────

OLLAMA_URL        = "http://localhost:11434"
KEEPALIVE_MINUTES = 10

VISION_KEYWORDS = {
    "gemma4", "gemma3n", "gemma3", "llava", "llava-llama3", "llava-phi3",
    "moondream", "bakllava", "minicpm-v", "llama3.2-vision", "mistral-small3.1",
    "qwen2.5vl", "qvq", "medgemma", "deepseek-ocr", "glm-ocr",
}

# Think 모드를 API 레벨에서 활성화할 모델 키워드
THINK_KEYWORDS = {
    "gemma4", "gemma3n", "qwq", "deepseek-r", "phi4-reasoning",
}

AUDIO_KEYWORDS  = {"gemma4", "medgemma"}
AUDIO_EDGE_TAGS = {"e2b", "e4b"}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

# ─── Rich 테마 ───────────────────────────────────────────────────────────────

theme = Theme({
    "header":    "bold white on #1a1a2e",
    "vision":    "bold #00ff9f",
    "audio_tag": "bold #ffd166",
    "text_only": "dim #888888",
    "model":     "bold #e0aaff",
    "prompt_c":  "bold #ffd166",
    "answer":    "#e8e8e8",
    "think":     "#a78bfa",
    "think_bg":  "#6d28d9",
    "info":      "bold #06d6a0",
    "warn":      "bold #ef476f",
    "dim_text":  "dim #666688",
    "border":    "#2d2d5e",
    "cmd":       "bold #74c0fc",
    "media_img": "bold #69db7c",
    "media_aud": "bold #ffd43b",
    "locked":    "dim #444466",
})

console = Console(theme=theme, highlight=False)

# ─── 터미널 입력 잠금 / 복원 ─────────────────────────────────────────────────

_saved_term_attrs = None

def lock_input():
    """AI 응답 스트리밍 중 터미널 키 입력을 무시하도록 설정."""
    global _saved_term_attrs
    fd = sys.stdin.fileno()
    try:
        _saved_term_attrs = termios.tcgetattr(fd)
        new_attrs = termios.tcgetattr(fd)
        # ECHO 끄기 + ICANON 끄기(raw-ish) + 입력 버퍼 flush
        new_attrs[3] &= ~(termios.ECHO | termios.ICANON)
        new_attrs[6][termios.VMIN]  = 0
        new_attrs[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, new_attrs)
        termios.tcflush(fd, termios.TCIFLUSH)  # 이미 버퍼에 쌓인 입력 버림
    except termios.error:
        pass  # 파이프/리다이렉트 환경이면 무시


def unlock_input():
    """스트리밍 완료 후 터미널 상태 복원."""
    global _saved_term_attrs
    if _saved_term_attrs is None:
        return
    fd = sys.stdin.fileno()
    try:
        termios.tcflush(fd, termios.TCIFLUSH)   # 스트리밍 중 눌린 키 전부 버림
        termios.tcsetattr(fd, termios.TCSANOW, _saved_term_attrs)
        _saved_term_attrs = None
    except termios.error:
        pass


# ─── 한글 2바이트 안전 커스텀 입력 ──────────────────────────────────────────
#
# rich.Prompt / input() 은 내부적으로 C readline 을 쓰는데,
# macOS/Linux 의 한글 IME 는 조합 완성 전 preedit 를 터미널에 직접 쓰고
# 완성 시 백스페이스(0x7f)를 byte 단위로 보내므로,
# Python 의 str(유니코드 char) 단위 버퍼와 어긋나 찌꺼기가 생깁니다.
#
# 해결: termios raw mode 로 직접 읽어 UTF-8 바이트를 조립 → str char 단위 버퍼
# 백스페이스는 char 1개(= 1~4 byte) 를 한꺼번에 제거하고 화면도 정확히 지웁니다.

def _char_display_width(ch: str) -> int:
    """한글·CJK 등 전각 문자는 터미널에서 2칸 차지."""
    import unicodedata
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def korean_safe_input(prompt_str: str) -> str:
    """
    termios raw mode 기반 한글 안전 입력.
    - 백스페이스: 유니코드 char 단위로 제거 (한글 2칸 보정)
    - Ctrl+C   : KeyboardInterrupt 발생
    - Enter    : 입력 확정
    """
    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)

    # 프롬프트 출력 (줄바꿈 없이)
    sys.stdout.write(prompt_str)
    sys.stdout.flush()

    buf: list[str] = []   # 확정된 유니코드 char 목록

    try:
        tty.setraw(fd)
        byte_buf = b""     # UTF-8 멀티바이트 조립 버퍼

        while True:
            b = os.read(fd, 1)
            if not b:
                continue

            byte_val = b[0]

            # ── Ctrl+C ──────────────────────────────────────────────
            if byte_val == 3:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                raise KeyboardInterrupt

            # ── Enter (CR or LF) ────────────────────────────────────
            if byte_val in (10, 13):
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                return "".join(buf)

            # ── Backspace (0x7f or 0x08) ────────────────────────────
            if byte_val in (127, 8):
                if buf:
                    removed = buf.pop()
                    w = _char_display_width(removed)
                    # 터미널에서 w칸 지우기: 커서 w칸 뒤로 → 공백 w칸 → 다시 w칸 뒤로
                    sys.stdout.write("\b" * w + " " * w + "\b" * w)
                    sys.stdout.flush()
                byte_buf = b""  # 조립 중이던 멀티바이트도 초기화
                continue

            # ── ESC 시퀀스 (방향키 등) 무시 ────────────────────────
            if byte_val == 27:
                # 이후 최대 2바이트 소비해서 버림
                try:
                    os.read(fd, 1)
                    os.read(fd, 1)
                except Exception:
                    pass
                continue

            # ── UTF-8 멀티바이트 조립 ───────────────────────────────
            byte_buf += b

            # 선행 바이트로 필요 길이 계산
            first = byte_buf[0]
            if first < 0x80:
                needed = 1
            elif first < 0xE0:
                needed = 2
            elif first < 0xF0:
                needed = 3
            else:
                needed = 4

            if len(byte_buf) < needed:
                continue  # 아직 바이트 더 필요

            try:
                ch = byte_buf.decode("utf-8")
            except UnicodeDecodeError:
                byte_buf = b""  # 깨진 시퀀스는 버림
                continue

            byte_buf = b""

            # 제어 문자 무시 (출력 가능한 문자만 수락)
            if ord(ch) < 32:
                continue

            buf.append(ch)
            sys.stdout.write(ch)
            sys.stdout.flush()

    except Exception:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        raise
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
        except Exception:
            pass


# ─── 헬퍼 ────────────────────────────────────────────────────────────────────

def is_vision_model(name: str) -> bool:
    base = name.lower().split(":")[0]
    return any(k in base for k in VISION_KEYWORDS)


def is_think_model(name: str) -> bool:
    lower = name.lower()
    return any(k in lower for k in THINK_KEYWORDS)


def is_audio_model(name: str) -> bool:
    lower = name.lower()
    base  = lower.split(":")[0]
    tag   = lower.split(":")[-1] if ":" in lower else ""
    return (
        any(k in base for k in AUDIO_KEYWORDS)
        and any(t in tag for t in AUDIO_EDGE_TAGS)
    )


def get_local_models() -> list[dict]:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        result = []
        for m in r.json().get("models", []):
            name     = m["name"]
            size_gb  = m.get("size", 0) / 1e9
            size_str = f"{size_gb:.1f} GB" if size_gb else "  -  "
            modified = m.get("modified_at", "")[:10]
            result.append({
                "name":     name,
                "size":     size_str,
                "vision":   is_vision_model(name),
                "audio":    is_audio_model(name),
                "think":    is_think_model(name),
                "modified": modified,
            })
        return result
    except requests.exceptions.ConnectionError:
        console.print("[warn]Ollama 서버에 연결할 수 없습니다. `ollama serve` 를 먼저 실행해주세요.[/warn]")
        sys.exit(1)


def encode_file(path_str: str) -> tuple[str, str]:
    p   = Path(path_str.strip("'\""))
    if not p.exists():
        raise FileNotFoundError(f"파일 없음: {p}")
    ext = p.suffix.lower()
    if ext not in IMAGE_EXTS | AUDIO_EXTS:
        raise ValueError(f"지원하지 않는 형식: {ext}")
    b64  = base64.b64encode(p.read_bytes()).decode()
    mime = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png",  ".gif": "image/gif",
        ".webp": "image/webp",
        ".wav": "audio/wav",  ".mp3": "audio/mpeg",
        ".flac": "audio/flac", ".ogg": "audio/ogg",
        ".m4a": "audio/m4a",
    }.get(ext, "application/octet-stream")
    return b64, mime


def unload_model(model_name: str):
    try:
        requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model_name, "prompt": "", "keep_alive": 0},
            timeout=10,
        )
        console.print(f"\n[info]GPU 해제 완료 ({model_name})[/info]")
    except Exception:
        pass

# ─── list 커맨드 ─────────────────────────────────────────────────────────────

def cmd_list():
    models = get_local_models()
    if not models:
        console.print("[warn]설치된 모델이 없습니다.[/warn]")
        return

    table = Table(
        box=box.ROUNDED,
        border_style="border",
        header_style="bold #c77dff on #0d0d1a",
        show_lines=False,
        expand=False,
        padding=(0, 1),
        title=Text("  Installed Ollama Models  ", style="bold white on #1a1a2e"),
        title_justify="left",
    )
    table.add_column("  #",      style="dim_text",  justify="right", width=4)
    table.add_column("Model",    style="model",      min_width=42)
    table.add_column("Vision",   justify="center",   width=9)
    table.add_column("Audio",    justify="center",   width=9)
    table.add_column("Think",    justify="center",   width=9)
    table.add_column("Size",     justify="right",    style="dim_text", width=9)
    table.add_column("Modified", style="dim_text",   width=11)

    for i, m in enumerate(models, 1):
        v_tag = Text("● yes", style="vision")    if m["vision"] else Text("○ no", style="text_only")
        a_tag = Text("● yes", style="audio_tag") if m["audio"]  else Text("○ no", style="text_only")
        t_tag = Text("● yes", style="think")     if m["think"]  else Text("○ no", style="text_only")
        table.add_row(str(i), m["name"], v_tag, a_tag, t_tag, m["size"], m["modified"])

    v_cnt = sum(1 for m in models if m["vision"])
    a_cnt = sum(1 for m in models if m["audio"])
    t_cnt = sum(1 for m in models if m["think"])

    console.print()
    console.print(table)
    console.print(
        f"  [dim_text]총 {len(models)}개[/dim_text]  "
        f"[vision]vision {v_cnt}[/vision]  "
        f"[audio_tag]audio {a_cnt}[/audio_tag]  "
        f"[think]think {t_cnt}[/think]  "
        f"[text_only]text-only {len(models)-v_cnt}[/text_only]\n"
    )

# ─── 모델 선택 ───────────────────────────────────────────────────────────────

def pick_model(models: list[dict], preselect: str = None) -> dict:
    if preselect:
        match = next((m for m in models if m["name"] == preselect), None)
        if match:
            return match
        console.print(f"[warn]모델 '{preselect}' 를 찾을 수 없습니다. 목록에서 선택합니다.[/warn]")

    vision_models = [m for m in models if m["vision"]]
    text_models   = [m for m in models if not m["vision"]]
    all_models    = vision_models + text_models

    def make_panel(title, rows, offset):
        t = Table(box=box.SIMPLE, show_header=False, padding=(0, 1), expand=False)
        t.add_column("num",   style="dim_text", justify="right", width=4)
        t.add_column("name",  style="model",    min_width=34)
        t.add_column("size",  style="dim_text", justify="right", width=9)
        t.add_column("flags", justify="left",   width=22)
        for i, m in enumerate(rows, offset + 1):
            flags_parts = []
            if m["vision"]: flags_parts.append("[vision]img[/vision]")
            if m["audio"]:  flags_parts.append("[audio_tag]aud[/audio_tag]")
            if m["think"]:  flags_parts.append("[think]think[/think]")
            flags = " ".join(flags_parts) if flags_parts else "[text_only]text[/text_only]"
            t.add_row(str(i), m["name"], m["size"], flags)
        return Panel(t, title=f"[bold]{title}[/bold]", border_style="border", expand=False)

    console.print()
    cols = []
    if vision_models:
        cols.append(make_panel("🖼  Vision / Audio", vision_models, 0))
    if text_models:
        cols.append(make_panel("💬  Text Only", text_models, len(vision_models)))
    console.print(Columns(cols, equal=False, expand=False))
    console.print()

    while True:
        try:
            raw = korean_safe_input("  모델 번호 입력 ❯ ")
            idx = int(raw.strip()) - 1
            if 0 <= idx < len(all_models):
                return all_models[idx]
        except (ValueError, KeyboardInterrupt):
            pass
        console.print(f"[warn]  1 ~ {len(all_models)} 사이 번호를 입력해주세요.[/warn]")

# ─── 배너 ────────────────────────────────────────────────────────────────────

def print_banner(model: dict):
    caps = []
    if model["vision"]: caps.append("[vision]● image[/vision]")
    if model["audio"]:  caps.append("[audio_tag]● audio[/audio_tag]")
    if model["think"]:  caps.append("[think]● think[/think]")
    if not caps:        caps.append("[text_only]○ text only[/text_only]")

    console.print(Panel(
        f"[model]{model['name']}[/model]   {'  '.join(caps)}   [dim_text]{model['size']}[/dim_text]\n\n"
        f"[dim_text]keepalive {KEEPALIVE_MINUTES}분 · Ctrl+C 종료[/dim_text]\n"
        f"[cmd]/image[/cmd] [dim_text]<경로>[/dim_text]  이미지 첨부    "
        f"[cmd]/audio[/cmd] [dim_text]<경로>[/dim_text]  오디오 첨부    "
        f"[cmd]/clear[/cmd]  해제    "
        f"[cmd]/media[/cmd]  확인    "
        f"[cmd]/model[/cmd]  재선택    "
        f"[cmd]/quit[/cmd]  종료",
        title="[bold white]🤖  Ollama Vision Chat[/bold white]",
        border_style="border",
        expand=False,
    ))

# ─── 미디어 상태 ─────────────────────────────────────────────────────────────

def show_media_status(media: dict):
    if not media:
        console.print("  [dim_text]첨부된 파일 없음[/dim_text]")
        return
    for kind, info in media.items():
        icon  = "🖼" if kind == "image" else "🔊"
        style = "media_img" if kind == "image" else "media_aud"
        console.print(f"  {icon} [{style}]{kind}[/{style}]  [dim_text]{info['name']}  ({info['size_kb']:.1f} KB)[/dim_text]")

# ─── 슬래시 커맨드 ───────────────────────────────────────────────────────────

def parse_slash(raw: str, model: dict, media: dict, models: list[dict], messages: list):
    """
    반환: (result, media, new_model, messages, reset_image_flag)
      reset_image_flag=True → 호출측에서 image_attached = False 로 리셋
    """
    parts = raw.strip().split(None, 1)
    cmd   = parts[0].lower()
    arg   = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/image":
        if not model["vision"]:
            console.print("  [warn]이 모델은 이미지를 지원하지 않습니다.[/warn]")
            return None, media, None, messages, False
        if not arg:
            console.print("  [warn]사용법: /image <경로>[/warn]")
            return None, media, None, messages, False
        try:
            p = Path(arg.strip("'\""))
            if p.suffix.lower() not in IMAGE_EXTS:
                raise ValueError(f"이미지 파일이 아닙니다 ({p.suffix}). 지원: jpg png gif webp")
            b64, _ = encode_file(arg)
            media["image"] = {"b64": b64, "name": p.name, "size_kb": p.stat().st_size / 1024}
            console.print(f"  [media_img]✅  이미지 첨부:[/media_img] [dim_text]{p.name} ({media['image']['size_kb']:.1f} KB)[/dim_text]")
        except Exception as e:
            console.print(f"  [warn]❌  {e}[/warn]")
        return None, media, None, messages, True

    if cmd == "/audio":
        if not model["audio"]:
            console.print(
                "  [warn]이 모델은 오디오를 지원하지 않습니다.[/warn]\n"
                "  [dim_text]오디오는 Gemma4 E2B/E4B 계열만 지원합니다.[/dim_text]"
            )
            return None, media, None, messages, False
        if not arg:
            console.print("  [warn]사용법: /audio <경로>[/warn]")
            return None, media, None, messages, False
        try:
            p = Path(arg.strip("'\""))
            if p.suffix.lower() not in AUDIO_EXTS:
                raise ValueError(f"오디오 파일이 아닙니다 ({p.suffix}). 지원: wav mp3 flac ogg m4a")
            b64, _ = encode_file(arg)
            media["audio"] = {"b64": b64, "name": p.name, "size_kb": p.stat().st_size / 1024}
            console.print(f"  [media_aud]✅  오디오 첨부:[/media_aud] [dim_text]{p.name} ({media['audio']['size_kb']:.1f} KB)[/dim_text]")
            console.print("  [dim_text]⚠  Ollama 오디오 처리 시 간헐적 crash 버그 있음 (issue #15333)[/dim_text]")
        except Exception as e:
            console.print(f"  [warn]❌  {e}[/warn]")
        return None, media, None, messages, True

    if cmd == "/clear":
        media    = {}
        messages = []
        console.print("  [info]대화 히스토리 & 첨부 파일 초기화됨[/info]")
        return None, media, None, messages, True

    if cmd == "/media":
        show_media_status(media)
        return None, media, None, messages, False

    if cmd == "/model":
        new_model = pick_model(models)
        print_banner(new_model)
        return None, {}, new_model, [], True

    if cmd == "/quit":
        return "__quit__", media, None, messages, False

    console.print(f"  [warn]알 수 없는 커맨드: {cmd}[/warn]  [dim_text]/image /audio /clear /media /model /quit[/dim_text]")
    return None, media, None, messages, False

# ─── Think 모드 처리 ──────────────────────────────────────────────────────────

def extract_think_and_answer(full_text: str) -> tuple[str, str]:
    """<think>...</think> 태그를 분리 → (thinking, answer)"""
    think_match = re.search(r"<think>(.*?)</think>", full_text, re.DOTALL)
    if think_match:
        thinking = think_match.group(1).strip()
        answer   = re.sub(r"<think>.*?</think>", "", full_text, flags=re.DOTALL).strip()
        return thinking, answer
    return "", full_text.strip()


def print_thinking_panel(thinking: str):
    if not thinking:
        return
    lines = thinking.split("\n")
    if len(lines) > 15:
        preview = (
            "\n".join(lines[:10])
            + f"\n[think]... ({len(lines)-10}개 줄 생략) ...[/think]\n"
            + "\n".join(lines[-3:])
        )
    else:
        preview = thinking
    console.print(Panel(
        f"[dim_text]{preview}[/dim_text]",
        title="[bold think]✨  Thinking Process[/bold think]",
        border_style="think_bg",
        expand=False,
    ))
    console.print()


# ─── 스트리밍 응답 ───────────────────────────────────────────────────────────

def chat_stream(
    model_name: str,
    prompt: str,
    messages: list,
    media: dict,
    image_attached: bool,
    use_think: bool,
):
    """
    스트리밍 응답 수신.
    - use_think=True → Ollama API think:true 활성화
    - message.thinking 필드(네이티브) + <think> 태그(레거시) 양쪽 처리
    - lock_input() / unlock_input() 으로 수신 중 키 입력 차단
    """

    # ── 미디어 첨부 ─────────────────────────────────────────────
    images_b64 = []
    if "image" in media and not image_attached:
        images_b64.append(media["image"]["b64"])
    if "audio" in media and not image_attached:
        images_b64.append(media["audio"]["b64"])

    current_message: dict = {"role": "user", "content": prompt}
    if images_b64:
        current_message["images"] = images_b64
        image_attached = True

    messages.append(current_message)

    payload: dict = {
        "model":      model_name,
        "messages":   messages,
        "stream":     True,
        "keep_alive": f"{KEEPALIVE_MINUTES}m",
    }
    if use_think:
        payload["think"] = True   # Ollama 0.7+ think 모드

    console.print(Rule(style="border"))
    console.print("[locked]  ⏸  AI 응답 중 — 입력이 잠겨 있습니다[/locked]")
    console.print()

    # ── 스트리밍 상태 ────────────────────────────────────────────
    full_response      = ""
    native_thinking    = ""    # message.thinking 네이티브 필드 누적
    in_tag_think       = False
    tag_think_done     = False
    native_think_shown = False

    lock_input()   # ★ 입력 잠금 시작
    try:
        with requests.post(
            f"{OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=180
        ) as resp:
            resp.raise_for_status()

            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                msg   = chunk.get("message") or {}

                # ── 네이티브 thinking 필드 ────────────────────────
                thinking_piece = msg.get("thinking", "")
                if thinking_piece:
                    native_thinking += thinking_piece
                    if not native_think_shown:
                        # 진행 중임을 캐리지 리턴으로 표시 (줄 유지)
                        sys.stdout.write("\r\033[2K[dim] ⏳  Thinking...\033[0m")
                        sys.stdout.flush()

                # ── content 스트리밍 ──────────────────────────────
                piece = msg.get("content", "")
                if piece:
                    full_response += piece

                    if not tag_think_done:
                        if "<think>" in full_response and not in_tag_think:
                            in_tag_think = True
                            sys.stdout.write("\r\033[2K")
                            sys.stdout.flush()
                            console.print("[dim_text]⏳  Thinking...[/dim_text]")

                        if in_tag_think and "</think>" in full_response:
                            in_tag_think   = False
                            tag_think_done = True
                            thinking_tag, answer_so_far = extract_think_and_answer(full_response)
                            console.print()
                            print_thinking_panel(thinking_tag)
                            if answer_so_far:
                                console.print(answer_so_far, end="", style="answer")

                        elif not in_tag_think and not tag_think_done:
                            console.print(piece, end="", style="answer")

                    else:
                        console.print(piece, end="", style="answer")

                if chunk.get("done"):
                    # 네이티브 thinking 을 아직 출력 안 했으면 지금 출력
                    if native_thinking and not native_think_shown:
                        sys.stdout.write("\r\033[2K")  # "Thinking..." 라인 지우기
                        sys.stdout.flush()
                        print_thinking_panel(native_thinking)
                        native_think_shown = True
                    break

    except requests.exceptions.ConnectionError:
        console.print("[warn]❌  Ollama 서버 연결 끊김.[/warn]")
        messages.pop()
        return messages, image_attached
    except Exception as e:
        console.print(f"[warn]❌  {e}[/warn]")
        messages.pop()
        return messages, image_attached
    finally:
        unlock_input()   # ★ 입력 잠금 해제 (예외 발생 시에도 반드시)

    console.print()
    console.print(Rule(style="border"))

    # 히스토리에 저장 (think 태그 제거)
    _, answer = extract_think_and_answer(full_response)
    messages.append({"role": "assistant", "content": answer if answer else full_response})

    return messages, image_attached

# ─── run 커맨드 ──────────────────────────────────────────────────────────────

def cmd_run(preselect: str = None):
    models = get_local_models()
    if not models:
        console.print("[warn]설치된 모델이 없습니다.[/warn]")
        sys.exit(1)

    model = pick_model(models, preselect)
    print_banner(model)

    media: dict    = {}
    messages: list = []
    image_attached = False

    def on_exit(sig=None, frame=None):
        unlock_input()   # 혹시 잠긴 상태면 해제
        unload_model(model["name"])
        console.print("[dim_text]👋  종료합니다.[/dim_text]")
        sys.exit(0)

    signal.signal(signal.SIGINT, on_exit)

    while True:
        console.print()

        # 첨부 상태 힌트
        hints = []
        if "image" in media: hints.append(f"🖼 {media['image']['name']}")
        if "audio" in media: hints.append(f"🔊 {media['audio']['name']}")
        hint_str = " ".join(hints) + " " if hints else ""

        try:
            raw = korean_safe_input(f"\033[93m❯\033[0m {hint_str}").strip()
        except KeyboardInterrupt:
            on_exit()

        if not raw:
            continue

        if raw.startswith("/"):
            result, media, new_model, messages, reset_flag = parse_slash(
                raw, model, media, models, messages
            )
            if reset_flag:
                image_attached = False
            if new_model:
                model = new_model
            if result == "__quit__":
                on_exit()
            continue

        messages, image_attached = chat_stream(
            model["name"], raw, messages, media, image_attached,
            use_think=model["think"],
        )

# ─── 진입점 ──────────────────────────────────────────────────────────────────

def print_usage():
    console.print(Panel(
        "[bold]python ollama_vision.py [cmd]list[/cmd][/bold]              설치된 모델 목록\n"
        "[bold]python ollama_vision.py [cmd]run[/cmd][/bold]               모델 선택 후 채팅\n"
        "[bold]python ollama_vision.py [cmd]run[/cmd] [dim_text]<model>[/dim_text][/bold]       모델 직접 지정\n\n"
        "[dim_text]채팅 중 슬래시 커맨드:[/dim_text]\n"
        "  [cmd]/image[/cmd] [dim_text]<경로>[/dim_text]   이미지 첨부 (jpg / png / gif / webp)\n"
        "  [cmd]/audio[/cmd] [dim_text]<경로>[/dim_text]   오디오 첨부 (wav / mp3 / flac) — E2B·E4B 한정\n"
        "  [cmd]/clear[/cmd]          첨부 해제 + 대화 초기화\n"
        "  [cmd]/media[/cmd]          현재 첨부 확인\n"
        "  [cmd]/model[/cmd]          모델 재선택\n"
        "  [cmd]/quit[/cmd]           종료\n\n"
        "[dim_text]Think 모드:[/dim_text]\n"
        "  Gemma4 등 thinking 모델은 Ollama API think:true 로 자동 활성화됩니다.\n"
        "  네이티브 thinking 필드와 <think> 태그 모두 시각화합니다.",
        title="[bold white]ollama_vision[/bold white]",
        border_style="border",
        expand=False,
    ))


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print_usage()
        return

    cmd = args[0]
    if cmd == "list":
        cmd_list()
    elif cmd == "run":
        preselect = args[1] if len(args) > 1 else None
        cmd_run(preselect)
    else:
        console.print(f"[warn]알 수 없는 커맨드: {cmd}[/warn]")
        print_usage()


if __name__ == "__main__":
    main()
