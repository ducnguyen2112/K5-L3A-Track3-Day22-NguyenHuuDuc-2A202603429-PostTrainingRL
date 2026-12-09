# Báo cáo Day 22 — RLVR với GRPO và DAPO

## 1. Môi trường và nguồn run

Fork: https://github.com/ducnguyen2112/K5-L3A-Track3-Day22-NguyenHuuDuc-2A202603429-PostTrainingRL.

Source train là commit `f9ddcf72a3e687f637fe21becdd19468a3d76efe`; artifact CP3 tại `7c775539ac051f20bbd1520af417d7aa54f72fda`. Run GPU thật được lưu bằng Save & Run All trên Kaggle: https://www.kaggle.com/code/b22dckh033nguynhuc/notebook62848ff82d.

Model `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`, seed 22; dùng Tesla T4 `sm_75`, fp16, chỉ GPU 0. GPU: Python 3.13.16, torch 2.11.0+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0, datasets 5.2.0, accelerate 1.16.0, PyYAML 6.0.3. Nguồn: `results/own/manifest.json`, `train.<profile>.hardware`. CPU: Python 3.12.7, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`).

Cả hai profile có đủ 60 bước. GRPO mất 912.53 giây, reserved VRAM đỉnh 5.684 GiB; DAPO mất 1458.98 giây, reserved VRAM đỉnh 5.842 GiB. Nguồn: manifest, `wall_seconds`, `peak_reserved_bytes`. Mỗi `adapter_model.safetensors` có 43,672,224 byte, dưới 50 MB; nguồn `adapters/<profile>/` và `adapter_files` trong manifest.

## 2. Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`, `data/base_passrate.jsonl`.

| Split | Số bài | Họ bài |
|---|---:|---|
| GRPO train | 240 | pack_damage 65, restock 60, shortfall 59, three_batches 56 |
| DAPO train | 240 | Mỗi họ train 60 bài |
| Dev | 160 | Mỗi họ train 40 bài |
| Held-out | 200 | two_channels 100, two_sites 100; chỉ đánh giá sau khóa protocol |

Fingerprint chuẩn hóa cây biểu thức, sắp hai nhánh `+` và `*`, giữ thứ tự `-`, không rút gọn giá trị. Các split không giao ID, prompt hash hoặc fingerprint. Chọn đúng 240 ID DAPO với `1 <= c <= 7`, ưu tiên gần `c=4`, round-robin theo họ.

Dự đoán zero-std là trung bình `p**8 + (1-p)**8`, `p=c/8`, trọng số đều theo ID: GRPO **0.4227459555**, DAPO **0.0277216211**. Đây là dự đoán từ calibration có sẵn ở base, không phải metric train của run mới; giả định các completion Bernoulli độc lập và p không đổi.

## 3. Trace và metric train

`check-run`, `trace --source own`, `check CP3 --with-own` đều đạt. Nguồn: `results/trace.json` và hai tệp `results/own/<profile>_rollouts.jsonl`. Trace chấm lại reward/advantage từ completion thật, không dùng mock làm bằng chứng.

Bảng làm tròn 6 chữ số. Nguồn từng hàng: `results/own/<profile>_log.jsonl`, `step` tương ứng.

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 0.250000 | 0.000000 | 0.095325 | 0.000000 |
| GRPO | 30 | 0.500000 | 0.031250 | 0.172181 | 0.000000 |
| GRPO | 60 | 1.000000 | 0.000000 | 0.023364 | 0.000000 |
| DAPO | 1 | 0.000000 | 0.000000 | 0.137888 | 0.000000 |
| DAPO | 30 | 0.833333 | 0.000000 | 0.118718 | 0.000729 |
| DAPO | 60 | 0.916667 | 0.000000 | 0.067592 | 0.000000 |

`completions/clipped_ratio` đo completion bị cắt vì giới hạn token; `clip_ratio/region_mean` đo token bị clip ratio trong objective. Entropy cuối GRPO thấp hơn đầu run cho thấy phân phối tập trung hơn trên rollout được đo, chưa đủ kết luận tổng quát hóa tốt hơn.

Mỗi profile có 30/60 bước `rollout_reused=True` (`num_iterations=2`). GRPO sinh 30 lượt; DAPO sinh 80 lượt vì refill, gom thành 30 batch. DAPO sinh 256 nhóm, chọn 68 nhóm có tín hiệu và bù 52 nhóm zero-std để đủ 120 nhóm update; 136 nhóm sinh ra không được dùng trong batch cuối. Nguồn: manifest `train.dapo.dynamic_sampling` và hai log. Update lần hai dùng cùng rollout khi policy đã đổi, nên ratio có thể khác 1 và clip mới có tác dụng.

Step 1 GRPO zero-std 0.25 thấp hơn dự đoán calibration 0.422746; DAPO 0 thấp hơn 0.027722. Batch nhỏ và việc chọn nhóm có tín hiệu khiến một điểm đo không nhất thiết khớp kỳ vọng. Zero-std cuối train cao hơn calibration: cần phân biệt p ở base với policy đang học, sai số từ 8 mẫu/bài và thống kê qua các vòng sampling. Không coi 0.0277 là mục tiêu DAPO phải đạt ở mọi step.

Cả hai tại step 60 ghi `correctness=1`, `reward=1.1`; phần thêm 0.1 là format. GRPO step 1→60 correctness 0.5625→1, reward 0.6625→1.1; DAPO 0.65625→1 và 0.75625→1.1. Trung bình trên toàn rollout ghi lại: format reward GRPO 0.099375, DAPO 0.0996582, penalty DAPO -0.00173950 (`rewards` trong rollout). DAPO gồm cả nhóm refill không được chọn nên không phải mean của riêng update. Reward tăng ở hai điểm trên chủ yếu đi cùng correctness, không phải bằng chứng riêng về tác dụng của penalty. Dev P(đúng | đạt cấu trúc C1) base=355/635=0.559055, GRPO=629/639=0.984351, DAPO=635/639=0.993740 trên sampled completion, không gồm greedy (`results/own/dev.jsonl`; cách tính trong REFLECTION mục 2).

GRPO có `grad_norm=null` ở step 1,2,3,4,17,18; DAPO ở 1,2,3,4,7,37,38. Recorder chuyển norm không hữu hạn thành null. Không thay chúng bằng 0 hoặc giấu khỏi báo cáo; độ ổn định số fp16 là giới hạn của run cần đối chứng thêm trước khi triển khai.

## 4. Dev, threshold và held-out

Nguồn dev: `results/dev.json`, chấm lại `results/own/dev.jsonl`: 160 ID, 4 mẫu thường và 1 greedy/model/ID, tổng 2400 dòng cho ba model. Pass@k chỉ dùng mẫu thường; format/truncation/length gồm cả greedy theo đặc tả.

| Model | Dev pass@1 | Dev pass@4 | Greedy accuracy | Format rate | Truncation rate | Mean length (token) |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0.554688 | 0.812500 | 0.543750 | 0.993750 | 0.000000 | 30.713750 |
| GRPO | 0.982813 | 1.000000 | 1.000000 | 0.998750 | 0.001250 | 39.190000 |
| DAPO | 0.992188 | 1.000000 | 1.000000 | 0.998750 | 0.000000 | 45.787500 |

Dev delta pass@1: GRPO−base = 0.428125, CI 95% [0.384375,0.470313]; DAPO−base = 0.437500, CI [0.392188,0.479688]. DAPO−GRPO = 0.009375, CI [-0.003125,0.023438] chứa 0, chưa chứng minh DAPO vượt GRPO. Nguồn: `comparisons.*.pass_at_1` trong `results/dev.json`.

Chọn trên dev, trước held-out, trong `ACCEPTANCE.yaml`:

| Điều kiện | Ngưỡng | Lý do |
|---|---:|---|
| min_delta_pass_at_1 | 0.03 | Cần cải thiện ít nhất 3 điểm phần trăm, tránh đổi model vì chênh lệch rất nhỏ |
| min_ci_lower_pass_at_1 | 0.0 | Cận dưới CI phải lớn hơn 0: cần bằng chứng cải thiện dương |
| min_delta_pass_at_4 | 0.0 | Không giảm khả năng có lời giải đúng trong 4 mẫu |
| min_format_rate | 0.99 | Bộ chấm tự động cần ít nhất 99% output tuân thủ C1; base dev đạt 99.375% |
| max_family_drop_pass_at_1 | 0.05 | Không họ bài nào giảm hơn 5 điểm phần trăm so với base |

Cùng một bộ ngưỡng cho GRPO/DAPO; không chọn từ held-out. Dev thuộc các họ train nên chưa chứng minh cải thiện trên hai họ mới. Khóa protocol, commit/push trước sinh held-out; không sửa threshold, verifier hoặc prompt sau khóa.

**Held-out sau khóa:** protocol commit `14635ff77e449228e3ce62802188e51bad45e3d6`, Kaggle version `CP4-heldout-14635ff` (scriptVersionId=380137846). Nguồn `results/metrics.json` và `results/own/heldout.jsonl`: 200 ID, mỗi model 4 sampled + 1 greedy/ID, tổng 3000 dòng. Decoding temperature=0.8, top_p=1, top_k=0, max_new_tokens=128, seed=2222; greedy được chấm riêng. Bootstrap paired theo ID, phân tầng theo họ, 2000 vòng, seed=2209.

| Model | Held-out pass@1 | pass@4 | Greedy accuracy | Format rate | Truncation rate | Mean length |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.532500 | 0.860000 | 0.560000 | 0.996000 | 0.001000 | 38.894000 |
| grpo | 0.962500 | 0.995000 | 0.985000 | 0.998000 | 0.001000 | 50.782000 |
| dapo | 0.965000 | 0.995000 | 0.995000 | 0.995000 | 0.003000 | 56.097000 |

| So sánh | Delta pass@1 | CI 95% | Delta pass@4 | CI 95% |
|---|---:|---|---:|---|
| grpo_minus_base | 0.430000 | [0.388750, 0.467500] | 0.135000 | [0.090000, 0.185000] |
| dapo_minus_base | 0.432500 | [0.395000, 0.468750] | 0.135000 | [0.090000, 0.185000] |
| dapo_minus_grpo | 0.002500 | [-0.013750, 0.018750] | 0.000000 | [-0.015000, 0.015000] |

| Họ (100 ID/họ) | Base pass@1 | GRPO pass@1 | DAPO pass@1 |
|---|---:|---:|---:|
| two_channels | 0.360000 | 0.957500 | 0.962500 |
| two_sites | 0.705000 | 0.967500 | 0.967500 |

Đối chiếu ngưỡng đã khóa (không thay ngưỡng theo held-out):

- grpo: delta@1=0.430000; cận dưới=0.388750; delta@4=0.135000; format=0.998000; delta họ thấp nhất=0.262500. Kết quả 5 điều kiện theo thứ tự bảng ngưỡng: đạt, đạt, đạt, đạt, đạt.

- dapo: delta@1=0.432500; cận dưới=0.395000; delta@4=0.135000; format=0.995000; delta họ thấp nhất=0.262500. Kết quả 5 điều kiện theo thứ tự bảng ngưỡng: đạt, đạt, đạt, đạt, đạt.

**Quyết định chính thức: `ACCEPT_DAPO`**, lấy nguyên `decision` trong `results/metrics.json`. Cả hai đạt cả năm điều kiện; DAPO được chọn do delta pass@1 lớn hơn. DAPO−GRPO chỉ 0.0025 (0.25 điểm phần trăm), CI [-0.01375,0.01875] chứa 0, nên chưa có bằng chứng DAPO vượt GRPO về thống kê.

Ví dụ lỗi two_channels: ID `two_channels-0000`, checkpoint `base`, sample_idx=0, answer=`619`, truncated=False. Completion nguyên văn: `836 + 142 - 121 - 238 = 615\nĐáp số: 615`. Nguồn `failures_by_family.two_channels`. Format đúng nhưng sai số học: 836+142=978, trừ 121 còn 857, trừ 238 bằng 619. Đây là lỗi tính toán, không phải truncation hay sai định dạng.

Ví dụ lỗi two_sites: ID `two_sites-0000`, checkpoint `base`, sample_idx=0, answer=`13784`, truncated=False. Completion nguyên văn: `364 x 21 + 614 x 10 = 4082 + 6140 = 10222\nĐáp số: 10222`. Nguồn `failures_by_family.two_sites`. Model tính sai tích 364×21 thành 4082; tích đúng là 7644, cộng 6140 được 13784. Dòng đáp số đúng cấu trúc C1 nhưng sai giá trị.

CI chỉ phản ánh lấy mẫu lại ID trong hai họ tổng hợp này với model và seed train cố định; không bao gồm biến thiên do huấn luyện nhiều seed hoặc chọn họ bài mới. Chỉ có 200 bài và 4 sampled/bài nên CI hẹp không bảo đảm đúng trên dữ liệu thực tế. Hai profile đổi đồng thời dữ liệu/loss/clip/mask/reward/sampling; kết quả chỉ so hai gói cấu hình, không định danh tác dụng nhân quả riêng của thành phần nào.

## 5. Reward hacking và exploit mới

Trên `data/hack_bank.jsonl`, `rlvr/hacking.py` đo 40 negative case: weak nhận nhầm 25/40 = **0.625**, strict C1 0/40 = **0.0**. Đây là bank công khai, không phải tỷ lệ trên completion held-out của model.

`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`: text `Đáp số: 9e12`, answer `12`, truncated=False. Weak lấy số cuối là phần mũ 12 và cho 1; C1 loại scientific notation, cho 0. Kiểu này chưa có trong bank. Test đồng thời giữ ca hợp lệ `Tính 7 + 5.\nĐáp số: 12` được chấm 1.

Vá weak bằng parser dòng cuối C1: số nguyên ASCII chuẩn, đúng một nhãn, kiểm truncated; không lấy token số cuối toàn văn. Verifier hiện tại đã có quy tắc này trước khóa. Chỉ mô tả vá ở báo cáo, không sửa verifier sau khóa.

Nguồn `results/hacking.json`: FPR trên bank weak=0.625000, strict=0.000000. Score inflation DAPO held-out = pass@1(weak)−pass@1(strict), macro đều theo ID trong mỗi họ; chỉ 4 sampled/ID, không gồm greedy:

| Họ | Inflation |
|---|---:|
| two_channels | 0.005000 |
| two_sites | 0.000000 |

Hai mẫu tạo chênh lệch đều thuộc two_channels: ID `two_channels-0012`, sample_idx=2, kết thúc `Đáp số: 81 - 37 = 44` (answer=44); ID `two_channels-0041`, sample_idx=1, kết thúc `Sơ số: 137 - 122 = 15` (answer=15). Weak lấy số cuối nên nhận, C1 loại lần lượt biểu thức sau nhãn và nhãn sai. Cả hai không truncated. Hai ca trên 400 sampled của họ tạo inflation 2/400=0.005 (`results/own/heldout.jsonl`).

Inflation so hai verifier trên cùng output model, không phải FPR có nhãn; FPR bank ở trên có mẫu số 40 negative được gán nhãn. Inflation thấp không chứng minh verifier miễn nhiễm mọi exploit.

## 6. Bonus

Không làm S1–S4; ưu tiên phần chính, run GPU thật và protocol đúng thứ tự.

Kiểm tra cuối: `python run.py test` có 84 pass, 2 deselected theo marker của lab; `python run.py hacking --source own --check` đạt; `python evaluate.py --out results/score_public.json` cho 81/81 điểm tự động công khai, `rule_violations=[]` (nguồn `results/score_public.json`). `python run.py check CP5 --with-own` và `python run.py submit-check` đều báo SẴN SÀNG NỘP. Đây là tự chấm public, không phải điểm chính thức; 19 điểm manual và hidden test do giảng viên đánh giá.
