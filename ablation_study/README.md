# Chạy ablation cue-JEPA

Thiết kế, điều kiện so sánh và giới hạn: [PLAN.md](PLAN.md).
Mỗi script mặc định chạy **50 epoch → calibration 722 live → test**, seed 42.
Chưa khởi chạy thí nghiệm khi tạo các script này.

## Chuẩn bị một lần trong terminal

```bash
cd /home/iec/disk2/TrongTV/SLIP/SLIP
conda activate manta
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
```

Script tự đặt `CUDA_MPS_PIPE_DIRECTORY=/tmp/stage-no-mps` và tạo thư mục này để
dùng CUDA trực tiếp như run tham chiếu. Nếu muốn chỉ định pipe khác, đặt
`ABLATION_MPS_PIPE_DIRECTORY=/duong/dan/pipe`. Script không restart dịch vụ MPS.
Python lấy từ môi trường đang kích hoạt; có thể đặt `PYTHON_BIN` bằng đường dẫn tuyệt đối.

## Các lệnh độc lập

| ID | Thí nghiệm | Lệnh train + test, seed 42 |
|---|---|---|
| A0 | Full cue-JEPA, train lại mốc đối chứng | `bash ablation_study/a0_full.sh` |
| A1 | Bỏ toàn bộ regularization | `bash ablation_study/a1_no_reg.sh` |
| A2 | Bỏ decorrelation/covariance | `bash ablation_study/a2_no_cov.sh` |
| A3 | Bỏ cue-margin | `bash ablation_study/a3_no_cue_margin.sh` |
| A4 | Bỏ energy separation | `bash ablation_study/a4_no_separation.sh` |
| B1 | Bỏ invariance | `bash ablation_study/b1_no_inv.sh` |
| B2 | Bỏ variance floor | `bash ablation_study/b2_no_var.sh` |
| B3 | Fine-tune 2 block backbone cuối | `bash ablation_study/b3_last2.sh` |
| B4 | Mean pooling trong cả training và test | `bash ablation_study/b4_mean_joint.sh` |
| B5 | Bỏ warmup regularization | `bash ablation_study/b5_no_warmup.sh` |
| B6 | Bỏ cả cue-margin và separation | `bash ablation_study/b6_no_discrimination.sh` |

Ưu tiên A1–A4 trước. A0 seed 42 đã có kết quả tại `results/dev_cue_jepa/`;
script A0 tạo run tái lập mới, không ghi đè run tham chiếu đó. B4 thay cả loss
training và pooling inference, không phải phép so sánh chỉ thay pooling lúc test.
Các ablation cần sửa kiến trúc/evaluator trong PLAN.md chưa có script chạy.

## Seed, chạy riêng train/test, xem lệnh

Cú pháp chung: `bash ablation_study/<case>.sh [seed=42] [all|train|test|dry-run]`.

```bash
# Xem cấu hình, không dùng GPU hoặc tạo output
bash ablation_study/a1_no_reg.sh 42 dry-run

# Chỉ train
bash ablation_study/a1_no_reg.sh 42 train

# Chỉ calibration + test checkpoint đã train đủ lịch
bash ablation_study/a1_no_reg.sh 42 test

# Train + test với seed khác để đo độ ổn định
bash ablation_study/a1_no_reg.sh 43
bash ablation_study/a1_no_reg.sh 44
```

`test` tái sử dụng calibration đã lưu nếu file hoàn chỉnh tồn tại; evaluator
kiểm tra checkpoint, manifest và scoring tương ứng. Nếu test output đã tồn tại,
script từ chối ghi đè. Nếu training bị ngắt, script không tự resume; cần kiểm tra
run đó, không dùng checkpoint chưa đủ 50 epoch để báo cáo như run hoàn chỉnh.

Muốn chạy bốn ablation ưu tiên tuần tự, dừng ngay khi có lỗi:

```bash
bash ablation_study/a1_no_reg.sh && \
bash ablation_study/a2_no_cov.sh && \
bash ablation_study/a3_no_cue_margin.sh && \
bash ablation_study/a4_no_separation.sh
```

## File đầu ra

Ví dụ A1 seed 42:

```text
checkpoints/ablations/a1_no_reg_s42/   # last.pth, best.pth, run.json, history
results/ablations/a1_no_reg_s42/       # calibration, metrics, predictions
logs/ablations/a1_no_reg_s42/          # launch.txt, train.log, test.log
```

Các thư mục này được Git ignore. Source/script/tài liệu trong `ablation_study/`
được theo dõi Git. Mỗi lần train từ pretrained, cùng split và protocol A0;
`all` chỉ test sau khi train thành công. Cấu hình chung nằm trong `run.sh`,
các script riêng chỉ chọn case; không nhân bản training code.
