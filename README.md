# Báo cáo tiến độ tuần 3 - Dự án Language Model Decoding

## 1. Mục tiêu

Dự án thử nghiệm và kiểm tra các chiến lược giải mã văn bản trên mô hình GPT-2:

- Greedy Search
- Beam Search
- Temperature Sampling
- Top-k Sampling
- Top-p (Nucleus) Sampling

Các thuật toán lõi được cài đặt trực tiếp trên logits và phân phối xác suất lấy từ
`model(input_ids).logits`. Chương trình không sử dụng `model.generate()` để thay thế
các bước giải mã.

## 2. Nội dung đã hoàn thành

- Tải GPT-2 và tokenizer bằng `models/model_loader.py`.
- Cài đặt các hàm giải mã trong thư mục `decoding/`.
- Tách hàm xử lý logits để kiểm thử riêng không cần sinh văn bản.
- Tạo bộ 80 prompt tiếng Anh trong `data/prompts.json`, chia thành 4 chủ đề:
  kể chuyện, kiến thức phổ thông, lập luận/gợi ý và sáng tạo/hội thoại.
- Viết unit test logits trong thư mục `tests/`:
  kiểm tra Greedy, Temperature, Top-k, Top-p và Beam Search.
- Chạy smoke test 5 prompt đầu tiên với 5 phương pháp, lưu 25 kết quả tại
  `results/smoke_test.json`.

Các kết quả này chủ yếu dùng để xác nhận quy trình và phát hiện lỗi, chưa phải kết quả
đánh giá đầy đủ trên toàn bộ 80 prompt.

## 3. Yêu cầu và cài đặt

Yêu cầu: Python 3.10 trở lên, PyTorch và Hugging Face Transformers.

```powershell
cd d:\Project-LM\decoding-project
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch transformers streamlit jupyter
```

Kiểm tra môi trường:

```powershell
python check_environment.py
```

## 4. Cách chạy chương trình

Chạy ứng dụng giao diện Streamlit:

```powershell
python -m streamlit run app.py
```

Mở địa chỉ hiển thị trong terminal, mặc định là `http://localhost:8501`.

Chạy thử mô hình và các phương pháp giải mã:

```powershell
python test_model.py
python test_greedy.py
python test_decoding_all.py
python test_beam.py
python test_top_k.py
python test_top_p.py
```

Chạy smoke test và lưu kết quả:

```powershell
python run_experiments.py
```

Kiểm tra phần xử lý logits không cần tải GPT-2:

```powershell
python -m unittest discover -s tests -p "test*.py"
```

Chạy notebook:

```powershell
python -m jupyter notebook experiments\experiment.ipynb
```

## 5. Kết quả tuần 3

- Môi trường, GPT-2 và tokenizer đã chạy được.
- Các hàm giải mã và unit test logits đã được tạo.
- Bộ 80 prompt và quy trình smoke test đã sẵn sàng.
- Latency đo ban đầu cho mỗi lần sinh 50 token mới: Greedy khoảng 7.6 giây,
  Beam Search khoảng 36.5 giây, Temperature/Top-k khoảng 7.9 giây và Top-p
  khoảng 8.5 giây. Đây chỉ là kết quả thử riêng, phụ thuộc cấu hình máy.

## 6. Cập nhật tuần 4

- `decoding/beam_search.py`: bổ sung length penalty (alpha), `min_new_tokens`
  và các tham số Beam Search; cấu hình trong thí nghiệm dùng beam width 5,
  alpha 0.6 và tối thiểu 0 token mới, trong thí nghiệm chỉ test riêng 
  `min_new_tokens` thì đặt tối thiểu 60 token với 80 tối đa.
- `decoding/combined.py`: kết hợp Temperature với Top-k hoặc Top-p để sinh văn
  bản; chỉ chọn một trong hai bộ lọc.
- `evaluation/`: gồm các file đo hiệu năng sinh, Distinct-n, repetition rate
  và perplexity.
- `models/model_loader.py`: hỗ trợ tải GPT-2 Medium để tính perplexity trong
  giai đoạn evaluation.
- `run_experiments_2.py`: chạy 7 phương pháp trên 20 prompt (5 prompt cho mỗi
  category); Greedy và Beam Search chạy một lần, 5 phương pháp sampling chạy
  với 3 seed, tổng cộng 340 kết quả lưu tại `results/raw_results.json`.
- `evaluate_results.py`: đọc `results/raw_results.json`, tính các chỉ số đánh
  giá và lưu chi tiết vào `results/evaluation_details.json`, tổng hợp vào
  `results/evaluation_summary.csv`.

## 7. Cập nhật tuần 5

- Đã loại 7 mẫu sinh rỗng khỏi bảng tính trung bình.
- Thay nội dung `.gitignore` bằng mẫu dành cho dự án Python.
- Đặt `min_new_tokens` cho tất cả phương pháp lấy mẫu, chạy lại thí nghiệm và
  báo cáo trung bình ± độ lệch chuẩn qua 3 seed: 42, 123 và 2026.
- Khảo sát `temperature ∈ {0.7, 1.0, 1.3}` ×
  `top-p ∈ {0.8, 0.9, 0.95}` trên 20 prompt (5 prompt/category), 3 seed;
  kết quả lưu trong `results/temperature_top_p_survey_20prompts.csv` và
  `results/temperature_top_p_survey_20prompts_distinct2_vs_perplexity.png`.
  Chạy bằng `python survey_temperature_top_p.py`; dữ liệu khảo sát 4 prompt
  trước đó được giữ nguyên.

## 8. Cập nhật tuần 6
- Trong thí nghiệm `min20_3seeds`, số mẫu của Greedy và Beam Search được tính
  theo 20 prompt duy nhất (không tính lặp lại qua 3 seed); hai phương pháp này
  dùng `no_repeat_ngram_size=3`. Chạy `python compare_repetition_min20_3seeds.py`
  để so sánh repetition rate trước/sau và lưu kết quả tại
  `results/repetition_comparison_min20_3seeds.csv`.
- Bổ sung demo Streamlit trong `app.py`: nhập prompt, chọn một trong 7 phương
  pháp giải mã, điều chỉnh độ dài và tham số phương pháp, rồi xem văn bản sinh.
  Greedy và Beam Search có tùy chọn ngăn lặp trigram. Khởi chạy bằng
  `python -m streamlit run app.py` (không chạy trực tiếp `python app.py`).

