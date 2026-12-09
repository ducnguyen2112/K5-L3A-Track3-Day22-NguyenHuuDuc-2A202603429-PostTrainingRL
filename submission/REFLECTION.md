# Phản tư Day 22

## 1. Zero-std và gradient

Với reward Bernoulli độc lập, xác suất cả nhóm có cùng reward là `p^G + (1-p)^G`. Với p=0.95, G=8, kết quả **0.663420431328125** (66.34%). Advantage cả nhóm bằng 0; khi beta=0 thì phần policy-gradient của nhóm bằng 0. Optimizer vẫn có thể cập nhật do nhóm khác hoặc trạng thái momentum.

Calibration dự đoán GRPO 0.4227459555, DAPO 0.0277216211 (`results/calibration.json`). Log bước 1 cho GRPO 0.25 và DAPO 0; bước 60 là 1 và 0.916667 (`results/own/<profile>_log.jsonl`, `frac_reward_zero_std`). Không thay calibration bằng p=0.95: p ở base, phân bố ID, số nhóm ít và dynamic sampling khác nhau. Khi policy giải đúng gần hết, nhóm toàn reward cao cũng zero-std; zero-std cao không đồng nghĩa model kém.

## 2. Format hay tính đúng

Chỉ lấy 640 completion sampled/model trên dev (`results/own/dev.jsonl`). Đạt C1 về cấu trúc nếu `parse_final_line(text) != None`; đúng dùng `verify_final_line(text, answer, truncated)`.

| Model | Số đạt cấu trúc C1 | Số đúng trong đó | P(đúng \| đạt C1) |
|---|---:|---:|---:|
| Base | 635 | 355 | 0.559055 |
| GRPO | 639 | 629 | 0.984351 |
| DAPO | 639 | 635 | 0.993740 |

Mẫu truncated vẫn có thể đạt cấu trúc nhưng bị strict chấm sai. Format base đã cao; accuracy có điều kiện tăng khoảng 42.53 và 43.47 điểm phần trăm. Gain dev chủ yếu là tính đúng hơn, nhưng đây là mô tả output, không chứng minh nguyên nhân riêng của một thành phần thuật toán. Không gộp greedy vào mẫu số này.

Held-out cho kết luận mô tả tương tự: trên 800 sampled/model, base có 796 output đạt cấu trúc, đúng 426, P(đúng | C1)=0.535176; GRPO 770/798=0.964912; DAPO 772/795=0.971069. Nguồn `results/own/heldout.jsonl`, cùng cách tính như dev. Đây không phải format rate gồm greedy trong bảng REPORT.

Log bước 1→60: GRPO correctness 0.5625→1, total reward 0.6625→1.1; DAPO correctness 0.65625→1, total reward 0.75625→1.1. Trên toàn rollout được ghi, mean format reward GRPO 0.099375, DAPO 0.0996582; mean penalty DAPO -0.00173950 (`<profile>_rollouts.jsonl`, `rewards`). DAPO gồm cả nhóm refill không được chọn, không phải mean riêng batch update. Không quy reward tăng chỉ cho format hoặc penalty.

## 3. Xếp hạng pass@1 và pass@4

Pass@1 đo xác suất đúng của một mẫu; pass@4 đo có ít nhất một mẫu đúng trong bốn mẫu. Checkpoint giải chắc vài bài nhưng luôn sai các bài khác có thể pass@1 cao mà pass@4 thấp hơn checkpoint tạo lời giải đa dạng trên nhiều ID. Nếu mọi ID có cùng p và mẫu độc lập thì `1-(1-p)^4` đơn điệu theo p, nhưng p thực tế khác nhau theo ID.

Dev (`results/dev.json`): pass@1 DAPO 0.992188 > GRPO 0.982813 > base 0.554688; pass@4 DAPO=GRPO=1 > base 0.8125. Held-out (`results/metrics.json`): pass@1 DAPO 0.965 > GRPO 0.9625 > base 0.5325, còn pass@4 DAPO=GRPO=0.995 > base 0.86. Hai bộ kết quả cho thấy thứ hạng có thể chuyển thành đồng hạng khi đổi k. Log bước 60 entropy GRPO 0.023364, DAPO 0.067592, so với bước 1 là 0.095325 và 0.137888. Entropy token train không phải entropy held-out và không bảo đảm đa dạng đáp án hữu ích.

## 4. CI và cỡ mẫu

Dev DAPO−GRPO pass@1=0.009375, CI 95% [-0.003125,0.023438] chứa 0 (`results/dev.json`). Held-out DAPO−GRPO pass@1=0.002500, CI 95% [-0.013750,0.018750] **chứa 0** (`results/metrics.json`). SE paired thực nghiệm SD(delta_ID)/sqrt(200)=0.008497, tính từ 4 sampled/ID của mỗi profile trong `results/own/heldout.jsonl`.

Với 200 bài độc lập, Bernoulli p=0.5, SE một accuracy xấp xỉ `sqrt(0.25/200)=0.03536` (3.54 điểm phần trăm). So hai accuracy độc lập có SE `sqrt(0.5/200)=0.05`. Run này paired cùng ID, mỗi ID có 4 mẫu; SE delta cần độ lệch chuẩn delta theo ID chia sqrt(200). Không coi 800 completion là 800 bài độc lập. Bộ chấm bootstrap paired theo ID, phân tầng theo họ.

Muốn nửa độ rộng CI 95% bằng 0.03, giả định variance delta=0.5 (hai Bernoulli độc lập p=0.5), cần `ceil(1.96^2*0.5/0.03^2)=2135` bài. Muốn phát hiện chênh 0.03 với power 80%, kiểm định hai phía 5%, xấp xỉ `ceil((1.96+0.84)^2*0.5/0.03^2)=4356`. Đây là hai mục tiêu khác nhau; chưa tính phụ thuộc hoặc hiệu ứng theo họ. Nên dùng variance paired đo trên dev để lập kế hoạch rồi khóa thiết kế mới.

## 5. Giới hạn nhân quả và đối chứng

Hai gói GRPO/DAPO cùng đổi tập ID, dynamic sampling, loss, clip, mask và reward. Các trường cấu hình chung, gồm cách scale reward, giữ nguyên; nguồn `train.<profile>.config` trong manifest. Chỉ kết luận về cả gói dưới model/seed/dữ liệu/decoding này; không gán gain cho riêng dynamic sampling hoặc token loss.

Đối chứng tiếp theo trên train/dev: giữ cùng 240 ID, seed, initialization, reward và ngân sách; chỉ bật/tắt dynamic sampling, ghi số nhóm sinh/giữ/bù và số completion thực tế. Sau đó đổi riêng loss, clip hoặc mask từng lần, so paired cùng dev, lặp nhiều seed. Không dùng held-out đã đo để chỉnh rồi báo lại cùng CI như một kiểm định mới.

## 6. Cảnh báo reward hacking

Theo dõi FPR trên negative bank, pass@1(weak)−pass@1(strict) theo họ, format/truncation và strict accuracy dev. Bank có weak FPR=25/40=0.625, strict=0/40 (`data/hack_bank.jsonl`, REPORT mục 5). Test mới `Đáp số: 9e12`, answer=12 bị weak nhận nhầm, strict loại; lời giải chuẩn đúng vẫn được nhận (`student_tests/test_reward_regression.py`).

Reward train tăng có thể do exploit, format, học thuộc hoặc penalty, không thay thế strict evaluation trên bài mới. Inflation DAPO held-out tính từ completion thật sau khóa (`results/hacking.json`, các giá trị cụ thể trong REPORT mục 5). Chênh weak−strict trên output model không phải FPR có nhãn: FPR dùng các negative đã gán nhãn.

## 7. Chọn RLVR, SFT hay DPO

RLVR hợp với số học có đáp án kiểm chứng được hoặc sinh code có sandbox/unit test; tín hiệu là đúng/sai hay điểm verifier rẻ, đáng tin, chống exploit. SFT hợp khi có lời giải mẫu tốt, ví dụ trích xuất hóa đơn theo schema hoặc quy trình trả lời hỗ trợ; tín hiệu là cặp input–output đã duyệt. DPO hợp khi khó viết verifier nhưng con người so được hai câu trả lời, ví dụ văn phong hoặc chất lượng giải thích; tín hiệu là chosen/rejected có tiêu chí nhất quán. Có thể SFT để có định dạng nền rồi RLVR/DPO theo tín hiệu thu được.

Các lựa chọn trên trả lời khung câu hỏi của lab. Không có nội dung slide 92 trong repository được cung cấp nên không tuyên bố đã đối chiếu nguyên văn slide.

## Khai báo dùng AI

Đã dùng Codex đọc đề, triển khai module CPU CP1–CP5 và regression test, chuẩn bị notebook tạm, thao tác chạy GPU Kaggle, kiểm tra/hash/import artifact, tính metric và soạn báo cáo/phản tư. Dùng Python/pytest và các lệnh chính thức check-run, trace, check, eval, hacking, evaluate.py, submit-check để kiểm lại ở các bước tương ứng; bằng chứng là artifact/log thật, không thay bằng mô phỏng. AI thực hiện commit/push theo yêu cầu. Đây là khai báo hỗ trợ tạo bài; không khẳng định học viên tự viết code hoặc đã đọc hiểu toàn bộ. Học viên cần tự đọc, kiểm tra nội dung và tự nộp link LMS.
