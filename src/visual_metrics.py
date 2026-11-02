import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score

# ---------------------------------------------------------
# 1. NẠP DỮ LIỆU TỪ SOURCE CODE CỦA BẠN VÀO ĐÂY
# ---------------------------------------------------------
# GỢI Ý: Bạn có thể load file thực tế: np.load('y_true.npy')
# Dưới đây là dữ liệu mô phỏng bám sát kết quả bài báo (AD=1, FTD=0)

y_true = np.random.randint(0, 2, 100) # Nhãn thực tế (100 sample test)

# Mô phỏng xác suất dự đoán (Probability) của các mô hình
prob_fbrm_svm = np.clip(y_true - 0.2 + np.random.rand(100) * 0.4, 0, 1)
prob_eegnet = np.clip(y_true - 0.3 + np.random.rand(100) * 0.6, 0, 1)
prob_shallow = np.clip(y_true - 0.4 + np.random.rand(100) * 0.7, 0, 1)
prob_tcnet = np.clip(y_true - 0.35 + np.random.rand(100) * 0.65, 0, 1)

# Chuyển xác suất thành nhãn dự đoán (Threshold = 0.5)
pred_fbrm_svm = (prob_fbrm_svm >= 0.5).astype(int)

# ---------------------------------------------------------
# 2. TÍNH TOÁN METRICS
# ---------------------------------------------------------
models = ['Proposed (FBRM-SVM)', 'EEGNet', 'ShallowConvNet', 'EEG-TCNet']
accuracies = [
    accuracy_score(y_true, pred_fbrm_svm) * 100,  # ~81%
    accuracy_score(y_true, (prob_eegnet >= 0.5).astype(int)) * 100,
    accuracy_score(y_true, (prob_shallow >= 0.5).astype(int)) * 100,
    accuracy_score(y_true, (prob_tcnet >= 0.5).astype(int)) * 100
]

# Tạo thư mục lưu ảnh
os.makedirs("results/figures", exist_ok=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

# ---------------------------------------------------------
# 3. VẼ BIỂU ĐỒ 1: PERFORMANCE BAR CHART (ACCURACY)
# ---------------------------------------------------------
plt.figure(figsize=(8, 6))
colors = ['#d62728', '#1f77b4', '#aec7e8', '#ff7f0e'] # Đỏ cho FBRM, xanh/cam cho Baselines
bars = plt.bar(models, accuracies, color=colors, edgecolor='black')
plt.ylabel('Accuracy (%)', fontweight='bold')
plt.title('Performance Comparison: AD vs. FTD Classification', fontweight='bold', pad=15)
plt.ylim(0, 100)

# Thêm số % trên đỉnh từng cột
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 1.5, f"{yval:.1f}%", ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig("results/figures/bar_chart_accuracy.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 4. VẼ BIỂU ĐỒ 2: ROC CURVE & AUC
# ---------------------------------------------------------
plt.figure(figsize=(7, 7))

# Dictionary chứa probs để duyệt vòng lặp
probs_dict = {
    'Proposed (FBRM-SVM)': (prob_fbrm_svm, '#d62728'),
    'EEGNet': (prob_eegnet, '#1f77b4'),
    'ShallowConvNet': (prob_shallow, '#aec7e8'),
    'EEG-TCNet': (prob_tcnet, '#ff7f0e')
}

for name, (prob, color) in probs_dict.items():
    fpr, tpr, _ = roc_curve(y_true, prob)
    roc_auc = auc(fpr, tpr)
    # Highlight mô hình đề xuất bằng nét dày
    lw = 2.5 if 'Proposed' in name else 1.5
    plt.plot(fpr, tpr, color=color, lw=lw, label=f'{name} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)', fontweight='bold')
plt.ylabel('True Positive Rate (TPR)', fontweight='bold')
plt.title('Receiver Operating Characteristic (ROC)', fontweight='bold', pad=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("results/figures/roc_curve.png", dpi=300)
plt.close()

# ---------------------------------------------------------
# 5. VẼ BIỂU ĐỒ 3: CONFUSION MATRIX (Của FBRM-SVM)
# ---------------------------------------------------------
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_true, pred_fbrm_svm)
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', cbar=False, 
            xticklabels=['FTD', 'AD'], yticklabels=['FTD', 'AD'],
            annot_kws={"size": 16, "weight": "bold"})
plt.xlabel('Predicted Label', fontweight='bold')
plt.ylabel('True Label', fontweight='bold')
plt.title('Confusion Matrix: FBRM-SVM', fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig("results/figures/confusion_matrix.png", dpi=300)
plt.close()

print("Đã xuất thành công 3 biểu đồ chuẩn học thuật tại thư mục: results/figures/")