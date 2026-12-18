# Kế hoạch ablation cue-JEPA

Ngày thiết kế: 2026-11-29. Nhánh: `dev`. Mốc code: `cb5a463`.
Trạng thái: **thiết kế thí nghiệm; chưa chạy các ablation mới**.
Phương pháp và dữ liệu: [CUE_JEPA.md](../CUE_JEPA.md).

## 1. Mục tiêu và kết quả tham chiếu

Xác định đóng góp của từng thành phần vào cue-JEPA đang giữ lại, dưới cùng
dữ liệu, ngân sách training và quy tắc calibration. Giả thuyết là regularization,
cue-margin và energy separation giúp phân biệt live/attack; ablation dùng để
kiểm chứng, không mặc định rằng mọi thành phần đều có ích.

| Phương pháp đã đo | APCER ↓ | BPCER ↓ | ACER ↓ | AUC ↑ |
|---|---:|---:|---:|---:|
| Base CLIP | 42.87% | 10.25% | 26.56% | 78.91% |
| A0: cue-JEPA đầy đủ, seed 42 | 22.53% | 0.46% | 11.49% | 96.94% |

Nguồn: [CSV so sánh](../reports/comparison_base_cue_jepa_2026-11-29.csv).
A0 dùng `checkpoints/dev_cue_jepa/last.pth`, epoch 50;
kết quả tại `results/dev_cue_jepa/test_metrics.json`.
SHA-256 checkpoint A0:
`ec7d23e02f8780d6a4268ecfe76872c33667f635f8adf2dfb056b3cc3f0dfd68`.

Base chỉ train live, chọn checkpoint bằng validation có spoof và ngưỡng Youden;
dev train live + spoof, dùng checkpoint cuối lịch và ngưỡng phân vị live.
Vì vậy chênh lệch base/dev **không tách riêng được đóng góp kiến trúc**.
Base là mốc so sánh toàn hệ thống, không phải hàng ablation cùng protocol.
Test hiện tại đã được xem nhiều lần trong quá trình phát triển; các kết quả mới
trên test này cần ghi là thăm dò. Kết luận tổng quát cần một tập test độc lập.

## 2. Điều kiện cố định

| Thành phần | Quy định |
|---|---|
| Train | `splits/cue/train.csv`: 10,777 frame = 5,388 live + 5,389 spoof |
| Monitor | `validation_live.csv`: 638 live; chỉ theo dõi training |
| Calibration | `calibration_live.csv`: 722 live; chỉ đặt ngưỡng sau training |
| Test | `test.csv`: 2,376 frame = 1,093 live + 1,283 spoof |
| Reserved | `reserved.csv`: 2,497 frame giữ ngoài training; chứa cả monitor/calibration live, không phải một tập độc lập để cộng thêm |
| Backbone | DINOv3 Tiny của Lightly, cùng pretrained weights; mặc định frozen |
| Cấu hình | 224 px; adapter 64; predictor width 192/depth 2/heads 6; 4 prompt token/cue; projector 128 |
| Training | Phase A từ pretrained; 50 epoch, batch 8, workers 0; AdamW LR 1e-4, weight decay 0.01 |
| Sampling | Replacement, cân bằng live/attack và cân bằng các attack cue; giữ nguyên manifest/cue catalog |
| Ngân sách | 1,347 step/epoch, tổng 67,350 optimizer step mỗi run hoàn chỉnh |
| Teacher | EMA 0.996; giữ nguyên hai view, mask và preprocessing |
| Regularization | Invariance 1; variance 1, target 0.1; covariance 0.01; warmup 5 epoch |
| Prediction | Reconstruction 1; cue-margin 0.25; separation 1; margin 0.1 |
| Scoring | Signed energy `Mg − Ma`; normalized softmin T=0.1; top-k 10% |
| Checkpoint báo cáo | `last.pth` sau đủ 50 epoch, không chọn `best.pth` bằng test |
| Calibration | Mỗi checkpoint tự tính lại phân vị live với alpha=0.01; giữ cùng 722 live |
| Evaluation | CUDA, batch 8, workers 0, cùng môi trường; không dùng checkpoint smoke |

Prompt hiện tại là **embedding học theo cue ID**; mô tả văn bản chỉ là metadata.
Không diễn giải kết quả thành khả năng hiểu ngôn ngữ hoặc zero-shot attack.

Giữ nguyên byte của manifests để không đổi SHA-256 mà checkpoint kiểm tra.
Hash train: `ba5ff563ad6110be6741fa60e36cc2b86e2202bb6345db1d323a08f7a038f2f9`.
Hash test: `32c4ba55b19995c57ebb4a1f5ea58a9eee88ece54b1f83197f670eda9b89c1fb`.
Các hash còn lại có trong `checkpoints/dev_cue_jepa/run.json`.
Không dùng `--init-checkpoint` từ A0 cho ablation Phase A: đó là nhánh adaptation
Phase B, không tương đương train lại từ cùng pretrained.

## 3. Đợt ưu tiên: chạy được ngay

Mỗi hàng thay đổi đúng nhóm loss được nêu; giữ nguyên kiến trúc và scoring.
So từng hàng với A0, không coi các chênh lệch là các đóng góp cộng được với nhau.

| ID | Thí nghiệm | Tham số khác A0 | Câu hỏi |
|---|---|---|---|
| A0 | Full cue-JEPA | Không đổi | Mốc tham chiếu |
| A1 | Không regularization | `--invariance-weight 0 --variance-weight 0 --covariance-weight 0` | Cả nhóm regularization có giúp không? |
| A2 | Không decorrelation | `--covariance-weight 0` | Phạt covariance ngoài đường chéo có giúp ngoài invariance/variance không? |
| A3 | Không cue-margin | `--cue-margin-weight 0` | Ràng buộc sai số cue đúng thấp hơn cue sai có giúp không? |
| A4 | Không energy separation | `--separation-weight 0` | Loss phân tách energy live/attack có giúp không? |

A1 vẫn giữ projector và hai view; trọng số regularization bằng 0 nên không
đóng góp gradient. Đây là ablation loss, không phải tối ưu tốc độ bằng xoá module.
A3/A4 vẫn sử dụng nhãn spoof qua các loss còn lại, không trở thành live-only.
Theo dõi cả collapse/NaN và phân bố score; không chỉ ghi train loss tổng vì
thang đo tổng loss thay đổi khi bỏ thành phần.

**Ngân sách:** đợt đầu chạy A1–A4 với seed 42: 4 run mới. Để báo cáo ổn định,
chạy tiếp A0–A4 với seed 43 và 44: thêm 10 run, tổng 14 run mới nếu tái sử dụng
A0 seed 42 đã đo. Giữ danh sách này cố định trước khi xem kết quả. Nếu cần
reproduce A0 cùng môi trường/code hiện tại, thêm 1 run và lưu riêng kết quả cũ;
không âm thầm thay số liệu tham chiếu. Một seed chỉ là kết quả thăm dò.

### Lệnh chạy

Xem [README.md](README.md) để kích hoạt môi trường, chạy riêng từng case,
chỉ train/test hoặc chạy tuần tự. Mỗi script tự calibration + test sau training.
Ví dụ: `bash ablation_study/a1_no_reg.sh 42`.

Để xác nhận 3 seed, chạy A0–A4 với seed 43 và 44 sau đợt seed 42:

```bash
for run_seed in 43 44; do
  bash ablation_study/a0_full.sh "$run_seed" && \
  bash ablation_study/a1_no_reg.sh "$run_seed" && \
  bash ablation_study/a2_no_cov.sh "$run_seed" && \
  bash ablation_study/a3_no_cue_margin.sh "$run_seed" && \
  bash ablation_study/a4_no_separation.sh "$run_seed" || break
done
```

## 4. Đợt mở rộng: tham số đã hỗ trợ

| ID | Thay đổi so với A0 | Lệnh chạy | Phạm vi kết luận |
|---|---|---|---|
| B1 | Bỏ invariance | `bash ablation_study/b1_no_inv.sh 42` | Đóng góp invariance khi còn variance/covariance |
| B2 | Bỏ variance floor | `bash ablation_study/b2_no_var.sh 42` | Vai trò chống co cụm của variance term |
| B3 | Fine-tune 2 block cuối | `bash ablation_study/b3_last2.sh 42` | Khác cả số tham số trainable và chi phí; cần ghi VRAM/thời gian |
| B4 | Mean thay top-k | `bash ablation_study/b4_mean_joint.sh 42` | Thay pooling trong cả loss training và inference |
| B5 | Không warmup regularization | `bash ablation_study/b5_no_warmup.sh 42` | Tác động lịch loss |
| B6 | Không cả hai loss phân biệt | `bash ablation_study/b6_no_discrimination.sh 42` | Reconstruction theo cue + regularization vẫn dùng nhãn cue |

B4 **không phải** ablation pooling chỉ lúc test: `topk_fraction` cũng được dùng
trong training. Tương tự, đổi `--temperature` khi train thay cả loss và scoring.
Chưa có lý do kết luận `last2` tốt hơn frozen trước khi đo đủ seed.

## 5. Ablation cần bổ sung code trước khi chạy

Không sửa tay checkpoint/calibration để vượt qua kiểm tra tính nhất quán.

| Thành phần | Thiết kế | Phần phải bổ sung |
|---|---|---|
| Relative energy | Trên cùng checkpoint: `Mg` so với `Mg − Ma` | Eval chọn score policy, ghi policy/hash vào calibration và kiểm tra lại khi test |
| Top-k inference | Trên cùng checkpoint: mean, top-5%, top-10%, top-20% | Override pooling dành riêng eval; mỗi policy calibration lại trên cùng live; không chọn k bằng test |
| Adapter | Residual adapter so với identity | Cờ identity thực sự; không dùng `--adapter-dim 0` vì hiện không hỗ trợ |
| EMA | EMA teacher so với teacher cố định từ khởi tạo | Cờ dừng teacher update; `--ema 1` không hợp lệ, `--ema 0` là hard-copy mỗi bước |
| Cue granularity | Live + một attack cue so với live + nhiều attack cue | Manifest mới và kiểm soát cùng phân bố sampling theo frame; không sửa manifest A0 |
| Cue conditioning | Predictor có cue so với predictor không điều kiện | Predictor/objective riêng, định nghĩa score thích hợp; không đặt prompt token bằng 0 |
| Supervision | So sánh matched live-only/live+spoof | Thiết kế lại loss/score hợp lệ cho live-only và cùng ngân sách; không chỉ xoá spoof khỏi CSV |
| Backbone | CLIP và DINO trong cùng cue-JEPA protocol | Wrapper patch features, normalization, budget và trainable policy phù hợp; base cũ không đáp ứng điều kiện này |

Với nhiều attack cue, sampler hiện cân bằng từng subtype. Gộp cue làm đổi trọng
số sampling; cần giữ cùng sampling theo frame để quy kết cho cue granularity.
Sampler và mask hiện dùng chung generator: khi đổi cơ chế sampling/masking,
cần tách generator hoặc lưu lịch sample/mask cho các cặp so sánh. Giữ cùng seed
không tự bảo đảm cùng mọi lần rút số ngẫu nhiên khi thay kiến trúc.

Đợt sensitivity calibration có thể dùng CLI hiện tại với alpha cố định trước
trong `{0.005, 0.01, 0.02, 0.05}`, output riêng mỗi alpha. Giữ alpha=0.01 làm
protocol chính, báo cáo toàn bộ grid; không lấy alpha có ACER test thấp nhất
làm kết quả chính. Đổi alpha trên cùng score chỉ đổi operating point, AUC giữ nguyên.

## 6. Continual learning: thực hiện sau Phase A

Chỉ chạy khi có domain/attack mới được xác minh và dữ liệu tách train,
calibration, test rõ ràng. Hiện chưa có kết quả xác nhận continual learning.
Không dùng tên file hoặc nhãn `domain` duy nhất để tuyên bố đã có nhiều domain.

Các đối chứng: không adaptation; thêm cue với `prompt-only`; thêm cue và update
shared model với `replay` + distillation. Cả hai chế độ adaptation đã có code,
nhưng đều cần mẫu gán nhãn cho cue mới. Replay phải bao phủ mọi cue cũ theo
kiểm tra hiện tại. Bỏ replay hoặc distillation khỏi shared adaptation cần thiết
kế thêm; CLI đang từ chối các cấu hình đó.

Sau mỗi domain, đo kết quả trên mọi domain đã gặp và mức suy giảm so với ngay
sau khi học domain đó. Chốt trước protocol calibration theo domain hoặc toàn
cục; không trộn các protocol trong cùng bảng. Luôn calibration lại sau thay đổi
checkpoint/cue; khi đo forgetting dùng cùng quy tắc calibration xuyên suốt.
Eval hiện ràng buộc một fixed test qua các phase: muốn ma trận nhiều test domain
cần thêm evaluator và provenance phù hợp trước khi chạy thí nghiệm này.

## 7. Ghi kết quả và cách diễn giải

Primary endpoint: ACER tại alpha=1% live calibration. Luôn báo cáo kèm APCER,
BPCER và AUC; giảm ACER phải được xem cùng đánh đổi bỏ sót attack/báo nhầm live.
Ghi threshold và empirical calibration BPCER cho từng run. Không yêu cầu threshold
giống nhau giữa các model vì thang score có thể khác.

| ID | Seed | APCER % ↓ | BPCER % ↓ | ACER % ↓ | AUC % ↑ | ΔACER so A0, điểm % | Trạng thái |
|---|---:|---:|---:|---:|---:|---:|---|
| A0 | 42 | 22.53 | 0.46 | 11.49 | 96.94 | 0 | Đã đo |
| A1 | 42 | — | — | — | — | — | Chưa chạy |
| A2 | 42 | — | — | — | — | — | Chưa chạy |
| A3 | 42 | — | — | — | — | — | Chưa chạy |
| A4 | 42 | — | — | — | — | — | Chưa chạy |

`ΔACER = ACER_ablation − ACER_full` theo cùng seed; giá trị dương ủng hộ ích lợi
của thành phần bị bỏ trong cấu hình đang xét. Tính từ giá trị gốc, không từ số
đã làm tròn. Khi đủ 3 seed, báo cáo từng seed, mean ± sample std và chênh lệch
theo cặp seed; không tuyên bố có ý nghĩa thống kê chỉ từ một run.

Mỗi run cần lưu: command đầy đủ, Git commit/dirty status, seed, `run.json`, lịch
loss, checkpoint SHA-256, manifests/cues/pretrained SHA-256, phiên bản Python/
PyTorch/CUDA/GPU, thời gian và peak VRAM nếu đo được; calibration JSON,
test metrics JSON, predictions CSV. Các thống kê môi trường/thời gian/VRAM chưa
được logger hiện tại lưu đầy đủ, cần ghi bổ sung khi tổ chức chạy. Schema CSV
đề nghị cho bước tổng hợp sau:

```csv
experiment_id,seed,git_commit,checkpoint_sha256,APCER_pct,BPCER_pct,ACER_pct,AUC_pct,threshold,calibration_BPCER_pct,TP,FN,FP,TN,epochs,steps,trainable_parameters,elapsed_seconds,peak_vram_mb,status
```

Nhãn subtype training có nguồn metadata phụ, chưa kiểm chứng thủ công; số frame
print chỉ 125 và sampler oversample subtype hiếm. Training có nhiều ảnh Zalo,
trong khi test hiện tại không có nhóm tên đó. Cần kiểm tra nguồn/cue và phân bố
score theo lớp để giải thích kết quả; chỉ báo APCER theo loại attack khi test có
nhãn subtype đáng tin. Group hiện suy từ filename, chưa chứng minh tách subject.
Nếu tính khoảng tin cậy trên frame, phải xét phụ thuộc giữa các frame cùng nguồn;
không coi mọi frame là quan sát độc lập hoặc biến filename group thành subject ID.
