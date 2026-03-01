# Video Translator CN -> VI (Offline Subtitle + Dubbing)

Project Python dịch video tiếng Trung sang tiếng Việt **100% offline** (không gọi API web) và tạo:

1. `output_vi.srt` (phụ đề tiếng Việt)
2. `output_dubbed.mp4` (video gốc + audio lồng tiếng Việt + nền gốc)
3. `output_subbed.mp4` (tuỳ chọn: burn phụ đề)

## Tính năng chính

- Tách audio từ video bằng `ffmpeg`
- ASR tiếng Trung với `faster-whisper` (chọn model + device + compute type)
- Chuẩn hoá text tiếng Trung và ghép segment ngắn
- Dịch offline Trung -> Việt bằng `transformers` (`nllb` hoặc `m2m100`)
- Có cache dịch (`translate_cache.json`) để chạy lại nhanh
- Xuất SRT và tuỳ chọn VTT
- TTS offline tiếng Việt (Coqui TTS), canh timeline theo segment
- Time-stretch nhẹ nếu audio TTS dài hơn slot
- Mix voice tiếng Việt với nền gốc, hỗ trợ ducking
- Burn subtitle vào video (optional)

---

## 1) Cài đặt trên Windows 10/11

### Bước 1: Cài Python

- Khuyên dùng Python 3.10 hoặc 3.11
- Tải tại: <https://www.python.org/downloads/windows/>
- Tick "Add Python to PATH" khi cài.

### Bước 2: Cài FFmpeg

Mở PowerShell (Run as Administrator):

```powershell
winget install Gyan.FFmpeg
```

Kiểm tra:

```powershell
ffmpeg -version
ffprobe -version
```

### Bước 3: Tạo virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Lần đầu chạy model (Whisper/NLLB/TTS) có thể cần tải weights về máy. Sau đó chạy offline bình thường từ cache local.

---

## 2) Chạy chương trình

File chạy chính: `main.py`

Ví dụ GPU:

```powershell
python main.py --input "in.mp4" --outdir "out" --device cuda --asr_model medium --compute_type float16 --translate_model nllb --tts_model "tts_models/multilingual/multi-dataset/xtts_v2" --tts_speaker "vi_female" --ducking --burn_subs --write_vtt
```

Ví dụ CPU:

```powershell
python main.py --input "in.mkv" --outdir "out" --device cpu --asr_model small --compute_type int8 --translate_model m2m100 --tts_model "tts_models/multilingual/multi-dataset/xtts_v2"
```

---

## 3) Cấu trúc thư mục

```text
.
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── src/
    ├── asr.py
    ├── translator.py
    ├── subtitle.py
    ├── tts.py
    ├── audio_utils.py
    ├── video_utils.py
    └── cache.py
```

---

## 4) Ý nghĩa các tham số CLI

- `--input`: đường dẫn video đầu vào (`.mp4/.mkv/.mov/.avi`)
- `--outdir`: thư mục output
- `--asr_model`: `tiny | base | small | medium | large-v3`
- `--device`: `cpu | cuda`
- `--compute_type`: `auto | float16 | int8`
- `--translate_model`: `nllb | m2m100`
- `--batch_size`: batch dịch
- `--tts_model`: tên model Coqui TTS
- `--tts_speaker`: speaker id (nếu model hỗ trợ multispeaker)
- `--ducking`: bật giảm nhạc nền khi có voice tiếng Việt
- `--burn_subs`: burn phụ đề vào video
- `--write_vtt`: xuất thêm `output_vi.vtt`

---

## 5) Output sinh ra

Trong thư mục `outdir`:

- `original.wav`: audio cho ASR (16kHz mono)
- `original_full.wav`: audio nền full
- `translate_cache.json`: cache bản dịch
- `vi_voice_full.wav`: timeline lồng tiếng Việt
- `mixed.wav`: audio sau mix
- `output_vi.srt`: phụ đề tiếng Việt
- `output_vi.vtt`: (tuỳ chọn)
- `output_dubbed.mp4`: video đã lồng tiếng
- `output_subbed.mp4`: (tuỳ chọn) video đã burn phụ đề

---

## 6) Chọn / đổi model TTS tiếng Việt

Mặc định code dùng:

- `tts_models/multilingual/multi-dataset/xtts_v2`

Bạn có thể thay bằng model tiếng Việt khác của Coqui TTS nếu máy đã có model đó.

Ví dụ:

```powershell
python main.py --input "in.mp4" --tts_model "<ten_model_khac>"
```

Nếu model cần `speaker`, truyền thêm `--tts_speaker "speaker_name"`.

---

## 7) Lỗi thường gặp

1. **Không tìm thấy ffmpeg**
   - Cài lại bằng `winget install Gyan.FFmpeg`
   - Mở terminal mới, kiểm tra `ffmpeg -version`

2. **Lỗi CUDA / thiếu VRAM**
   - Chạy `--device cpu`
   - Giảm model ASR: `--asr_model small` hoặc `base`
   - Giảm `--batch_size`

3. **Hết RAM khi dịch/TTS**
   - Dùng `--translate_model m2m100` (nhẹ hơn trong vài máy)
   - Giảm `--batch_size`

4. **Video không có audio/speech**
   - Pipeline sẽ báo lỗi ASR trả về 0 segment.

---

## 8) Gợi ý hiệu năng

- Có GPU NVIDIA: dùng `--device cuda --compute_type float16`
- CPU yếu: dùng `--asr_model tiny/small` + `--compute_type int8`
- Tận dụng cache dịch: không xoá `translate_cache.json` nếu chạy lại cùng nội dung.
