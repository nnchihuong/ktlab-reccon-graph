# Nhận diện Nguyên nhân Cảm xúc trong Hội thoại (RECCON — Hướng 3: Đồ thị)

Dự án giải quyết bài toán **Subtask 2: Causal Emotion Entailment (CEE)** trên tập dữ liệu **RECCON-DD (Fold 1)** theo hướng kết hợp **Transformer (`roberta-base`, ~125M tham số)** và **Mạng nơ-ron đồ thị (R-GCN)** trên đồ thị hội thoại.

## 1. Cấu trúc thư mục

```text
.
├── notebooks/
│   ├── 01-reccon-eda.ipynb          # Khám phá dữ liệu (EDA) & vẽ biểu đồ phân tích
│   ├── 02-roberta-baseline.ipynb    # Fine-tune RoBERTa-base làm baseline & lưu checkpoint
│   └── 03-gnn-reccon.ipynb          # Trích embedding, dựng đồ thị, train GNN, ablation & phân tích lỗi
├── figures/
│   ├── eda_distance.png
│   ├── eda_imbalance.png
│   ├── eda_dd_vs_ie.png
│   ├── sample_graph.png
│   └── error_analysis.png
├── report/
│   └── main.tex                     # Mã nguồn báo cáo LaTeX
├── config.yaml                      # Toàn bộ cấu hình siêu tham số thực nghiệm
└── README.md
```

## 2. Yêu cầu môi trường & Cài đặt

Các notebook được thiết kế để chạy trực tiếp trên **Kaggle Notebook** (GPU `Tesla T4`, bật Internet):

- Python 3.10+
- PyTorch, Transformers (`roberta-base`), PyTorch Geometric (`torch_geometric`)
- `pandas`, `scikit-learn`, `matplotlib`, `networkx`

Nếu chạy cục bộ:
```bash
pip install torch transformers torch_geometric pandas scikit-learn matplotlib networkx
git clone https://github.com/declare-lab/RECCON.git
```

## 3. Thứ tự chạy thực nghiệm

1. **Task 1 — EDA (`notebooks/01-reccon-eda.ipynb`):**
   - Tải dữ liệu RECCON từ GitHub (`declare-lab/RECCON`).
   - Thống kê cấu trúc JSON/CSV, phân bố cảm xúc, mất cân bằng nhãn và vẽ 3 biểu đồ EDA (`eda_distance.png`, `eda_imbalance.png`, `eda_dd_vs_ie.png`).

2. **Task 2 (Giai đoạn 1) — Baseline (`notebooks/02-roberta-baseline.ipynb`):**
   - Fine-tune `roberta-base` trên cặp câu `dailydialog_classification_train_without_context.csv` (Fold 1) trong 3 epochs (`lr=2e-5`, `batch_size=32`, `max_length=128`).
   - Lưu model tốt nhất theo Valid Macro F1 vào `saved_roberta_baseline` (đạt chuẩn tại Epoch 2) và đánh giá trên tập Test.

3. **Task 2 (Giai đoạn 2) — Mô hình Đồ thị (`notebooks/03-gnn-reccon.ipynb`):**
   - Nạp lại `saved_roberta_baseline` để trích xuất vector embedding 768 chiều (mean-pooling) cho từng câu đơn lẻ dạng `<emotion> </s> <utterance>`, lưu ra `utt_embs.pt`.
   - Dựng đồ thị có hướng cho từng hội thoại với các cạnh $j \to i$ ($j \le i$): `0` (self-loop), `1` (cùng người nói), `2` (khác người nói).
   - Huấn luyện và so sánh `MLP`, `GCN`, `GAT`, `R-GCN`, `R-GCN + Dist`, `R-GCN + Dist + W1.8`; thực hiện Ablation Study và phân tích lỗi.

## 4. Tóm tắt kết quả chính (RECCON-DD Fold 1 Test)

| Mô hình | Pos F1 | Neg F1 | Macro F1 |
| :--- | :---: | :---: | :---: |
| RoBERTa-base (Paper `w/o CC`) | 56.64 | 85.13 | 70.88 |
| **RoBERTa-base Baseline (tự chạy)** | 57.02 | 86.56 | 71.79 |
| MLP (không đồ thị) | 56.62 | 85.45 | 71.03 |
| GCN (2 lớp) | 61.95 | 84.50 | 73.23 |
| GAT (2 lớp) | 61.62 | 84.53 | 73.08 |
| R-GCN (2 lớp) | 63.35 | 88.29 | 75.82 |
| R-GCN + Dist | 65.40 | 88.56 | 76.98 |
| R-GCN + Dist + W1.8 (2 lớp) | 66.88 | 88.63 | 77.76 |
| **R-GCN + Dist + W1.8 (1 lớp — Ablation tốt nhất)** | **67.91** | **88.69** | **78.30** |

*Xem chi tiết cấu hình tại [`config.yaml`](config.yaml) và phân tích đầy đủ trong báo cáo LaTeX.*
