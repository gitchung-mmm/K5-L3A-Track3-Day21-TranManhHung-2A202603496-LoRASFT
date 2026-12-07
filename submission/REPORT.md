# LAB 21 · Báo cáo

Nhóm: Trần Mạnh Hùng (MSSV: 2A202603496, cá nhân) · Máy: Google Colab Tesla T4 (15 GB VRAM, fp16 train / fp32 eval) · Adapter: live do học viên tự train
Đường: LogiX (mặc định, train contract A `tool`, đo regression trên contract B `sql`) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3A-Track3-Day21-TranManhHung-2A202603496-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: https://drive.google.com/drive/folders/1OxraKZTViJPRtSKCPnGp4uQi2IhKvmJG · Công cụ AI đã dùng: Antigravity (hỗ trợ cấu hình notebook Colab, xử lý lỗi OOM/GGUF và rà soát đối chiếu số liệu từ `results/`)

## 1 · Mask audit
Trên dòng mẫu `A-0002` (decision 3/4), chỉ **37 / 1,194 token (3.1%)** thuộc quyết định cuối `<tool_call>…</tool_call><|im_end|>` mang loss; toàn bộ system prompt, schema 6 tool, prompt người dùng, lịch sử trước đó, `<tool_response>` và tiền tố `<think>\n\n</think>\n\n` đều bị mask (`-100`). Tool result bị loại khỏi loss vì đó là phản hồi từ môi trường SQLite chứ không phải đầu ra của model — tính loss lên nó sẽ dạy model tự bịa observation và làm loãng gradient (như ở mode `everything`: 1,194 token). Việc tách mỗi quyết định thành một dòng đảm bảo prompt lúc inference luôn là prefix chính xác của text lúc train (`prompt_alignment_ok = True`), thay vì chỉ khớp 1/4 lượt khi render cả trajectory.

## 2 · Train
Config: LoRA `r=16`, `α=32`, `dropout=0.05`, `target_modules=all-linear` (10,092,544 / 606,142,464 tham số, 1.67%), `lr=2e-4` (cosine, warmup 10 bước), `effective_batch=8`, `epochs=1.0`, `seed=21` · rows: **1,040** dòng quyết định từ pool LogiX (1,058 trajectory đọc vào → 782 qua verdict filter → 727 sau dedupe, tách chặt theo `task_id` với `assert_no_leak` giữa 360 task train và 60 task dev; 34,400 / 1,118,648 token mang loss = 3.08%) · thời gian: **11.7 phút** (`703.5 s`, 130 bước).
Training loss giảm rất nhanh từ `0.6453` (bước 5) xuống `0.0121` (bước 30) và `0.0038` (bước 130), cho thấy adapter khớp tốt chuỗi token mục tiêu trên tập train. Tuy nhiên không thể dùng loss để kết luận chất lượng vì loss teacher-forced từng bước không phản ánh khả năng gọi chuỗi tool đa lượt khép kín, tuân thủ đúng 5 luật vận hành trên database thật, hay mức độ tổng quát hoá trên task dev chưa thấy.

## 3 · Base vs adapted trên cùng dev task IDs (60 task/contract, k = 3, temp = 0.7, toàn bộ run `live`)

| | prompt | pass^1 | pass^k | format | prompt tok/call | tokens / solved |
|---|---|---|---|---|---|---|
| base (zero-shot) | zero | 0.11 | 0.07 | 1.00 | 947 | 15,714 |
| base (prompt tốt nhất) | few | 0.28 | 0.25 | 1.00 | 1,917 | 14,207 |
| adapted (`adapters/n21-lora`) | zero | 0.97 | 0.97 | 1.00 | 1,054 | 3,449 |
| regression: contract B (`sql`) | base → adapted (`few`) | 0.28 → 0.23 | 0.17 → 0.12 (`Δ = -0.05`) | 0.67 → 0.77 | 471 → 471 | 1,816 → 2,237 |

*(Giá trị chính xác 4 chữ số thập phân từ `results/compare.json`: `pass_k` base best = `0.25`, adapted = `0.9667`; regression SQL base = `0.1667`, adapted = `0.1167`, `delta = -0.05`.)*

Kết luận: LoRA SFT **thắng áp đảo** prompt tốt nhất của base (`few-shot`) trên contract A (`tool`), đẩy `pass^3` từ **0.25 → 0.97** (+71.7 điểm %, gấp ~3.9 lần) đồng thời giảm chi phí **4.1 lần** (`14,207` → `3,449` token/task giải được) nhờ bỏ được 4 ví dụ dài trong prompt và giảm mạnh lượt hỏng. Đổi lại, trên contract B không được train (`sql`, cùng prompt `few`), `pass^3` giảm nhẹ từ **0.17 → 0.12** (`Δ = -0.05`, tương đương 3/60 task) dù `format` tăng (`0.67 → 0.77`), cho thấy hiện tượng suy giảm nhẹ năng lực ngoài miền khi chỉ fine-tune đơn tác vụ.

## 4 · Export (30 dev tasks trùng khớp, k = 3, `llama.cpp b12977`, `llama-server --jinja`)

| file | MB | pass^1 | pass^k | format |
|---|---|---|---|---|
| trước export (HF · cùng 30 task) | — | 0.98 | 0.97 | 1.00 |
| `n21-f16.gguf` | 1198.2 | 1.00 | 1.00 | 1.00 |
| `n21-Q8_0.gguf` | 639.4 | 1.00 | 1.00 | 1.00 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.97 | 0.97 | 1.00 |

Chat template được đóng gói đầy đủ bên trong file GGUF (`template_in_gguf = true`) và chạy khớp trên cùng 30 task ID (`same_task_ids = true`). Quá trình merge + convert + lượng tử hoá **không làm mất chất lượng**: `f16` và `Q8_0` đạt `1.00` (nhỉnh hơn `0.97` của HF trong biên dao động sampling `temp=0.7`), còn `Q4_K_M` nén dung lượng xuống **3 lần** (`396.7 MB`) mà vẫn giữ nguyên `pass^3 = 0.97` (`0.9667`) và `format = 1.00`.

## 5 · Điều chúng tôi chưa chắc
Phép đo còn một số giới hạn: (1) chỉ đánh giá trên 60 task dev ở bước 3 và 30 task dev ở bước 4 (nên sai lệch 1 task đã làm `pass^3` dịch 1.7–3.3 điểm %); (2) chạy một seed huấn luyện (`seed=21`) và `k=3` lượt sampling ở `temperature=0.7`; (3) dữ liệu LogiX là synthetic với tập quy tắc và schema cố định, chưa kiểm chứng độ bền khi gặp yêu cầu ngoài phân phối hoặc thay đổi schema tool; (4) chưa đánh giá thêm bản base `many-shot` do tràn VRAM T4 (14.56 GiB) khi inference ở `fp32` với `batch=16`.

## 6 · Thí nghiệm Bonus (+10đ tối đa · kết quả lưu trong `results/bonus/`)

### 6.1 · Export với `--no-template-kwargs` (+2đ · `results/bonus/export_no_template_kwargs.json`, 15 dev tasks, k = 3)

| cấu hình (`template_kwargs_sent = false`) | MB | pass^1 | pass^k | format |
|---|---|---|---|---|
| trước export (HF · cùng 15 task) | — | 0.96 | 0.93 | 1.00 |
| `n21-f16.gguf` (không gửi `enable_thinking=false`) | 1198.2 | 0.40 | 0.27 | 0.90 |
| `n21-Q4_K_M.gguf` (không gửi `enable_thinking=false`) | 396.7 | 0.36 | 0.27 | 0.92 |

Khi bỏ `chat_template_kwargs={"enable_thinking": false}`, `llama-server --jinja` không báo lỗi hệ thống nhưng `pass^3` **sụp đổ từ `0.93` xuống `0.27` (−66.7 điểm %)** trên cả `f16` lẫn `Q4_K_M`, đồng thời `format` tụt từ `1.00` xuống `0.90–0.92`. Nguyên nhân là chat template Qwen3 trong GGUF mặc định bật chế độ suy luận (không chèn block `<think>\n\n</think>\n\n` rỗng như lúc train), làm lệch prefix train/inference và khiến model sinh chuỗi `<think>…</think>` dài dễ chạm trần `max_new_tokens=160` trước khi hoàn tất `<tool_call>`.

### 6.2 · So sánh `--target q_proj,v_proj` với `all-linear` ở cùng số tham số (+3đ · `results/bonus/qv_comparison.json`, 60 dev tasks, k = 3)

Để khớp số tham số với `all-linear` (`r=16`, `α=32`, 22,528 chiều/layer → 10,092,544 tham số), cấu hình chỉ attention `q_proj,v_proj` (5,120 chiều/layer) được đặt `r = round(16 × 22528 / 5120) = 70` và `α = 140` (giữ nguyên tỉ lệ `α/r = 2.0`, đạt 10,035,200 tham số — khớp 99.4%).

| Target modules | r / α | Trainable params | Thời gian train | `tool` zero `pass^1` | `tool` zero `pass^k` | `tool` tok/solved | `sql` few `pass^k` (regression vs base `0.17`) |
|---|---|---|---|---|---|---|---|
| `all-linear` (chính) | 16 / 32 | 10,092,544 | 11.7 phút | 0.97 | 0.97 (`0.9667`) | 3,449 | 0.12 (`0.1167`, Δ = −0.05) |
| `q_proj,v_proj` | 70 / 140 | 10,035,200 | 9.5 phút | 0.97 | 0.95 (`0.9500`) | 3,443 | 0.18 (`0.1833`, Δ = +0.02) |

Nhận xét: Ở cùng ngân sách ~10.0M tham số, `all-linear` đạt `pass^3` cao hơn trên contract được train (`0.9667` vs `0.9500`), phù hợp với nhận định của *LoRA Without Regret* rằng thích ứng thêm các lớp MLP tăng năng lực biểu diễn cho tác vụ mục tiêu. Tuy nhiên `q_proj,v_proj` train nhanh hơn ~19% và **giữ nguyên năng lực trên contract không train (`sql` `0.1833` so với base `0.1667`, không bị tụt như `all-linear`)** nhờ giữ đóng băng hoàn toàn các lớp MLP.

### 6.3 · Train cả hai contract (`--contracts tool sql`) và bài toán đo regression (+5đ · `results/bonus/both_contracts_summary.json`, 60 dev tasks/contract, k = 3)

Train cùng cấu hình LoRA (`r=16`, `α=32`, `all-linear`, `lr=2e-4`, `1 epoch`, `10,092,544` tham số) trên **1,407 dòng** (`1,040` tool + `367` sql; 46,029 token supervised = 3.76%; 176 bước; **14.4 phút** `866.0 s`; loss `0.8046 → 0.0008`), chấm trên cùng 60 dev task IDs mỗi contract:

| Model / Adapter | Contract | Prompt | pass^1 | pass^k | format | tokens / solved |
|---|---|---|---|---|---|---|
| `adapted` (`tool` only) | tool | zero | 0.97 | 0.97 (`0.9667`) | 1.00 | 3,449 |
| `adapted` (`tool + sql`) | tool | zero | 0.97 | 0.97 (`0.9667`) | 1.00 | 3,449 |
| `base` | sql | zero | 0.00 | 0.00 (`0.0000`) | 0.00 | — |
| `base` | sql | few | 0.28 | 0.17 (`0.1667`) | 0.67 | 1,816 |
| `adapted` (`tool` only) | sql | few | 0.23 | 0.12 (`0.1167`) | 0.77 | 2,237 |
| `adapted` (`tool + sql`) | sql | **zero** | **0.96** | **0.95 (`0.9500`)** | **1.00** | **302** |
| `adapted` (`tool + sql`) | sql | few | 0.77 | 0.75 (`0.7500`) | 1.00 | 666 |

Nhận xét kết quả:
- Học đồng thời cả hai contract **không hề làm giảm hiệu năng trên `tool`** (giữ nguyên `pass^3 = 0.9667`, `3,449` tok/solved), đồng thời đẩy `sql` từ `0.17` (`base-few`) lên **`0.95` (`both-zero`)** — tăng +78.3 điểm % và giảm chi phí token **6.0 lần** (`1,816 → 302`).
- Đáng chú ý, trên adapter `tool + sql`, prompt **`zero` (`0.95`) thắng hẳn `few` (`0.75`)** vì lúc train toàn bộ dữ liệu SQL dùng system prompt `zero`; chèn thêm 4 ví dụ `few` lúc inference làm lệch phân phối prefix so với lúc train.

**Khi train cả hai contract, đo regression bằng gì?**
Lúc này cả `tool` lẫn `sql` đều đã nằm trong tập train nên tập dev của chúng chỉ đo **tổng quát hoá trong miền (in-distribution generalization)** chứ không còn là regression check cho hiện tượng quên kiến thức (catastrophic forgetting). Để đo regression đúng nghĩa, phải dùng **một benchmark ngoài hai contract đã train** (chấm cùng item IDs, cùng prompt giữa `base` và `adapted`), cụ thể: (1) một tác vụ/contract thứ ba held-out trong cùng miền (ví dụ hỏi-đáp chính sách vận hành không gọi tool hoặc schema/tool mới chưa xuất hiện khi train); (2) một lát cắt cố định từ benchmark năng lực tổng quát (như `IFEval` cho tuân thủ chỉ dẫn, `GSM8K` cho suy luận số học, hoặc QA tiếng Việt); và (3) bộ kiểm tra hội thoại/từ chối thông thường để đảm bảo model không tự phát sinh `<tool_call>` hay ```` ```sql ```` ngoài ý muốn khi người dùng trò chuyện bình thường.
