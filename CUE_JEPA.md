# CUE-LQ: Energy-Based Cue Maps with Live-Quantile Thresholding for Open-World Face Anti-Spoofing

**CUE-LQ** là tên phương pháp; mô hình dùng cue-conditioned EMA JEPA.
Tên file `cue_jepa_*.py`, lớp `CueJEPA`, đường dẫn output và định dạng
checkpoint/calibration được giữ để tương thích với các thí nghiệm đã chạy.

Bản theo sơ đồ được triển khai trong `cue_jepa_*.py`. Đây là phương pháp **có
giám sát bằng live và spoof**, với **calibration chỉ dùng live**. Lần chạy 50 epoch
đã hoàn tất và được test trên tập cố định; xem kết quả ở cuối tài liệu.

## Mô hình và loss

- Backbone: DINOv3 ViT-T/16 được Lightly distill, 192 chiều, dùng weight và mã
  nguồn đã pin trong `pretrained/dinov3`. Đây không phải một checkpoint Tiny do
  Meta phát hành. Mặc định đóng băng backbone; `--backbone-mode last2` cho phép
  fine-tune hai block cuối với LR riêng.
- Adapter residual bottleneck đặt **sau đầu ra patch của backbone**, không cài
  vào từng transformer block. Student nhận ảnh có mask **trước attention**.
  Predictor cũng thay token bị che bằng query, tránh nhìn thấy nội dung cần đoán.
- Teacher nhận ảnh đầy đủ, stop-gradient, adapter cập nhật EMA sau optimizer
  step: `ξ ← m ξ + (1−m) θ`. Khi mở `last2`, teacher có bản sao backbone và cập
  nhật EMA tương ứng. Backbone frozen dùng chung vì trọng số không đổi.
- Mỗi cue có một nhóm embedding học được. Cue live và các cue attack điều kiện
  hóa predictor bằng prefix token và query shift. **Không có text encoder**:
  `description` là mô tả cho người đọc, không tạo ngữ nghĩa zero-shot. Phải có
  ví dụ ảnh gắn nhãn để học cue mới.
- Target và prediction được chuẩn hóa L2 từng patch. Sai số là tổng bình phương
  sai khác trên các chiều, đúng dạng khoảng cách L2 bình phương, nằm trong [0, 4].
  Cách chuẩn hóa này là lựa chọn triển khai bổ sung so với hình.
- Hai view ColorJitter giữ nguyên vị trí patch. Một mask chung trong minibatch
  giúp regularization không bị chi phối bởi việc lấy các vùng khác nhau.

Với `M_c,i = ||normalize(ŷ_c,i) − normalize(y_i)||²`, cue đúng của ảnh là `c*`:

```text
L_match = mean sai số cue đúng trên patch bị che
L_cue   = mean max(0, margin + mean(M_c*) − mean(M_c)), c != c*
L_sep   = mean max(0, margin − sign(label) × topk(E trên patch bị che))
          sign(live) = −1, sign(spoof) = +1
L_pred  = L_match + 0.25 L_cue + 1.0 L_sep

L = L_pred + warmup × (L_inv + L_var + 0.01 L_cov)
```

Đây là regression và margin có giám sát giữa các giả thuyết cue, **không phải
InfoNCE/contrastive giữa các ảnh trong batch**. Các thành phần margin là phần
bổ sung để cue live/attack không cùng học một đáp án rồi bị predictor bỏ qua.
`L_inv`, variance floor và off-diagonal covariance tính trên projector của
đặc trưng context, pooled trên các patch nhìn thấy, thống kê theo ảnh trong batch.
Projector không tham gia tính điểm inference. Warmup mặc định 5 epoch;
variance target 0.1. Các hệ số đều lưu trong `run.json` và checkpoint.

## Điểm số và đánh giá

```text
Mg_i = M_live,i
Ma_i = −T × (logsumexp(−M_attack,i / T) − log K)
E_i  = Mg_i − Ma_i
S    = mean của ceil(topk_fraction × số patch) giá trị E_i lớn nhất
τ    = Q_(1−alpha)(S trên tập calibration live)
spoof nếu S > τ
```

Mặc định T=0.1, top-k=10%, alpha=1%. Chuẩn hóa `log K` tránh phụ thuộc giả tạo
vào số cue khi tất cả sai số attack bằng nhau. **Energy có thể âm**; không clamp,
không min-max, không sigmoid. Inference dùng bốn mask lát phủ: mỗi patch được
đo đúng một lần khi nó bị che, rồi mới top-k trên toàn ảnh.

Phân vị dùng `method='higher'`; `nextafter` chuyển quy tắc `>` sang hàm metrics
dùng `>=`, xử lý đúng trường hợp nhiều điểm bằng ngưỡng. Đây là BPCER thực nghiệm
trên frame calibration, không bảo đảm BPCER khi domain thay đổi. Test xuất APCER,
BPCER, ACER, AUC và confusion counts. Không dùng test để chọn ngưỡng hoặc epoch.

## Dữ liệu

```bash
python prepare_cue_data.py --holdout-splits splits/cue --output-dir /tmp/cue_rebuilt
```

Manifests đã có sẵn trong `splits/cue/`; training dùng trực tiếp các file này.
Lệnh trên tái tạo vào thư mục mới, giữ nguyên các holdout đang sử dụng; thư mục
đích phải rỗng hoặc chưa tồn tại. Không cần tái tạo split để chạy ablation.
Đã chuẩn bị sẵn cho bộ hiện tại:

| Cue training | Số frame |
|---|---:|
| live | 5.388 |
| print | 125 |
| replay | 1.449 |
| attack_unspecified | 3.815 |

5.388 live giữ nguyên từ split base; 5.389 spoof lấy từ `train/`, loại bỏ toàn bộ
holdout base. Giữ nguyên live monitoring 638, live calibration 722 và test 2.376
frame từ `val/`. `reserved.csv` bảo vệ cả phần spoof validation của base.
Không lấy ảnh test để học cue hay adaptation.

Print/replay được nối theo basename duy nhất từ các danh sách
`SSAN_edited/data_for_training_SSAN/{photo,replay_clear,replay_notclear}/list.csv`;
nhãn 1=live ở nguồn phụ được đảo về quy ước 0=live của repo. Match mơ hồ được giữ
`attack_unspecified`; không tự gán Zalo thành replay. Đây là metadata phụ,
**chưa phải annotation loại tấn công đã kiểm chứng thủ công**. Hash nguồn, số mẫu
và provenance được lưu trong `splits/cue/metadata.json` và `train.csv`.

Sampler lấy có hoàn lại, cân bằng tổng live/attack rồi cân bằng các loại attack.
Print ít mẫu nên sẽ được lấy lặp nhiều; đây là một lựa chọn cần ablation sau,
không làm tăng số ảnh độc lập. Group dựa trên tên nguồn, không bảo đảm tách người
hay loại hết ảnh trùng nội dung. Domain mặc định là ID bộ dữ liệu, chưa mô phỏng
chuỗi domain thực tế.

## Training và test trên server

Chạy từ thư mục repo, trong môi trường `manta`. Cấu hình CUDA trực tiếp đã được
dùng để kiểm thử, với thư mục pipe riêng vì shared MPS của server trước đó bị treo:

```bash
cd /home/iec/disk2/TrongTV/SLIP/SLIP
conda activate manta
export CUDA_VISIBLE_DEVICES=0
mkdir -p /tmp/stage-no-mps
export CUDA_MPS_PIPE_DIRECTORY=/tmp/stage-no-mps
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

python cue_jepa_train.py \
  --device cuda --epochs 50 --batch-size 8 --workers 0 \
  --backbone-mode frozen --learning-rate 1e-4 \
  --output-dir checkpoints/dev_cue_jepa

python cue_jepa_eval.py \
  --device cuda --batch-size 8 --workers 0 \
  --checkpoint checkpoints/dev_cue_jepa/last.pth \
  --output-dir results/dev_cue_jepa --mode all
```

Nếu chọn fine-tune, dùng một run khác với `--backbone-mode last2
--backbone-learning-rate 1e-6`. Phase B kế thừa cấu hình kiến trúc từ parent,
không thay đổi kiến trúc bằng các flag Phase A.

Chỉ giữ `last.pth` và `best.pth`, không sinh file theo epoch. `last.pth` ghi đè
mỗi 200 step và cuối epoch; `best.pth` theo live reconstruction chỉ để chẩn đoán.
Dùng **last sau đủ lịch** cho báo cáo. Checkpoint chứa student, teacher, cues,
projector, cấu hình và lịch sử split; không chứa optimizer/RNG để resume đúng
trạng thái. `--init-checkpoint` bắt đầu giai đoạn adaptation mới, không phải resume
run bị ngắt. Không ghi đè thư mục run cũ.

Có thể tách `--mode calibrate` và `--mode test --calibration <calibration.json>`.
Calibration khóa hash checkpoint, cue list, cấu hình score và manifest; thay
weight/cue/domain phải tạo calibration mới. Đường dẫn input training lưu trong
checkpoint phải còn tồn tại và có cùng hash để đánh giá có thể kiểm tra provenance.
`--max-steps` và `--allow-partial-checkpoint` chỉ phục vụ debug, kết quả được đánh
dấu chưa hoàn tất và không dùng như một thí nghiệm 50 epoch.

## Phase B: domain mới và cue mới

Chuẩn bị CSV có header:

```csv
path,label,group,cue_id,domain
domain2/live_01.jpg,0,subject_a,live,domain2
domain2/mask_01.jpg,1,subject_b,fabric_mask,domain2
```

Ảnh phải nằm trong `--data-root`; nhãn 0=live, 1=spoof. Thêm cue vào **cuối**
bản sao `cues.json`, giữ nguyên cả ID, thứ tự, nhãn và mô tả các cue cũ:

```json
{"id": "fabric_mask", "label": 1, "description": "a fabric covering worn to disguise identity"}
```

Chỉ dùng ví dụ fabric mask được xác nhận là tấn công trong protocol: người thật
đeo khẩu trang không tự động trở thành spoof.

Hai chế độ:

1. `--adaptation prompt-only`: chỉ train embedding mới, khóa toàn bộ mô hình chung,
   cue cũ và teacher. Cần ảnh gắn nhãn cue mới. Sai số từng cue cũ được giữ nguyên;
   energy tổng hợp và ngưỡng vẫn có thể thay đổi khi tăng K. Chế độ này không
   fine-tune backbone/adapter theo domain mới.
2. `--adaptation replay`: khóa embedding cũ, cập nhật phần mô hình đang được phép
   học (adapter/predictor/projector, cộng last2 nếu parent bật). Bắt buộc có replay
   từ **training lịch sử**, đủ mọi cue cũ, không trùng nhóm với incoming manifest.
   Thêm distillation prediction của cue cũ và projector từ bản snapshot parent
   trên cả dữ liệu mới và replay. Teacher tiếp tục EMA. Replay/distillation giảm
   rủi ro quên; không bảo đảm các dự đoán cũ bất biến. Cần đánh giá forgetting theo
   domain trước khi kết luận continual learning tốt.

Ví dụ sau khi đã chuẩn bị các file domain thật:

```bash
python cue_jepa_train.py \
  --init-checkpoint checkpoints/dev_cue_jepa/last.pth \
  --adaptation replay \
  --train-manifest splits/domain2/train.csv \
  --replay-manifest splits/domain2/replay.csv \
  --cues splits/domain2/cues.json \
  --calibration-manifest splits/domain2/calibration_live.csv \
  --epochs 10 --batch-size 8 --workers 0 --device cuda \
  --output-dir checkpoints/dev_cue_jepa_domain2

python cue_jepa_eval.py \
  --checkpoint checkpoints/dev_cue_jepa_domain2/last.pth \
  --calibration-manifest splits/domain2/calibration_live.csv \
  --output-dir results/dev_cue_jepa_domain2 --device cuda --mode all
```

Toàn bộ training và holdout qua các phase được giữ trong provenance. Code chặn
đưa holdout cũ vào training mới và đưa training cũ vào calibration mới, cả theo
path lẫn group. Test benchmark cố định qua các phase. Nếu dùng một data root mới,
phải giữ truy cập được ảnh và manifest của benchmark/replay tương ứng.

## Kết quả so với base

Lần chạy hoàn chỉnh `checkpoints/dev_cue_jepa/last.pth`, 50 epoch, đã test trên
cùng 2.376 ảnh với base CLIP:

| Phương pháp | APCER ↓ | BPCER ↓ | ACER ↓ | AUC ↑ | TP / FN spoof | FP / TN live |
|---|---:|---:|---:|---:|---:|---:|
| Base CLIP | 42,87% | 10,25% | 26,56% | 78,91% | 733 / 550 | 112 / 981 |
| CUE-LQ | **22,53%** | **0,46%** | **11,49%** | **96,94%** | 994 / 289 | 5 / 1.088 |

Kết quả gốc ở `results/base_safe/test_metrics.json` và
`results/dev_cue_jepa/test_metrics.json`; báo cáo so sánh ở
`reports/comparison_base_cue_jepa_2026-11-29.docx`. CUE-LQ dùng thêm spoof để
training và chọn ngưỡng theo phân vị live, nên kết quả tốt hơn của cả pipeline
không chứng minh riêng từng thành phần kiến trúc đóng góp bao nhiêu. Cần ablation
EMA/adapter, cue, regularization và replay nếu muốn phân tích nguyên nhân.

## Xác minh triển khai (2026-11-29)

- Toàn bộ suite sau dọn dẹp: **42 tests passed**, bao gồm kiểm thử CUE-LQ. Có kiểm thử
  train → calibration → test, Phase B replay, đóng băng cue cũ, stop-gradient/EMA,
  dấu energy, ties ở phân vị và chống trùng split qua các phase.
- GPU RTX 5090 với weight Tiny thật: lần chạy chính đã hoàn tất 50 epoch,
  batch 8, backbone frozen; checkpoint `last.pth` được đánh dấu hoàn tất.
- Tải lại checkpoint thành công; inference trả energy map 14×14. Chạy thêm
  một backward step với `last2`, kiểm tra gradient student và teacher không có
  gradient; loss hữu hạn. Phase B được kiểm tra bằng dữ liệu/encoder toy trong
  unit/integration tests, chưa chạy thí nghiệm continual learning thực tế.
- Đã có APCER/BPCER/ACER/AUC từ test cố định, ghi ở bảng trên.
- Sau khi tách các hàm dùng chung khỏi dev cũ, checkpoint 50 epoch được tải lại
  và cho đúng cùng score của ảnh test đầu tiên trên CUDA với batch size 8.
