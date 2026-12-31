# Learning curve cho phân loại cảm xúc tiếng Việt
## Learning curve for Vietnamese sentiment classification: TF-IDF+LR vs TextCNN vs PhoBERT on UIT-VSFC #
**Trạng thái:** đang thực hiện (work in progress).

## Câu hỏi nghiên cứu
Cần bao nhiêu dữ liệu có nhãn để mô hình fine-tune (PhoBERT) vượt được
TF-IDF + Logistic Regression và TextCNN tự huấn luyện trên UIT-VSFC?

## Mô hình
1. TF-IDF + Logistic Regression (scikit-learn)
2. TextCNN tự viết bằng PyTorch
3. Fine-tune PhoBERT

## Dữ liệu
UIT-VSFC (Nguyen et al., 2018). Giấy phép không rõ nên repo không chứa dữ liệu,
chạy `python src/data.py` để tải về.

```bash
pip install -r requirements.txt
python src/data.py    # tải, kiểm tra, tạo splits/train_subsets.csv
python -m pytest      # test bằng dữ liệu giả
```

## Kết quả
Sẽ cập nhật.

## Giới hạn
Một dataset, một miền (phản hồi sinh viên), số seed hạn chế.
