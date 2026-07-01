import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

# Cấu hình trang
st.set_page_config(page_title="Demo Máy Học - CSM.812", layout="wide")
st.sidebar.title("Danh mục bài thi")

# Menu điều hướng
menu = st.sidebar.selectbox("Chọn bài toán để Demo:", 
                            ["Câu 1: Naive Bayes", 
                             "Câu 2: Cây quyết định", 
                             "Câu 3: DBSCAN", 
                             "Câu 4: PCA"])

if menu == "Câu 1: Naive Bayes":
    st.header("Phân lớp hoa Iris bằng Naive Bayes")
    st.markdown("Dựa trên tập dữ liệu huấn luyện gồm 10 mẫu (5 Setosa, 5 Virginica).")
    
    col1, col2 = st.columns(2)
    with col1:
        petal_length = st.selectbox("Chọn Petal Length:", ["Ngắn", "Trung bình", "Dài"], index=1)
    with col2:
        petal_width = st.selectbox("Chọn Petal Width:", ["Hẹp", "Trung bình", "Rộng"], index=1)
    
    if st.button("Dự đoán"):
        st.subheader("1. Tính toán xác suất (MAP):")
        
        p_len_setosa = {"Ngắn": 0.8, "Trung bình": 0.2, "Dài": 0.0}
        p_wid_setosa = {"Hẹp": 0.8, "Trung bình": 0.2, "Rộng": 0.0}
        
        p_len_vir = {"Ngắn": 0.0, "Trung bình": 0.4, "Dài": 0.6}
        p_wid_vir = {"Hẹp": 0.0, "Trung bình": 0.4, "Rộng": 0.6}
        
        p_setosa = 0.5
        p_vir = 0.5
        
        l_s = p_len_setosa[petal_length]
        w_s = p_wid_setosa[petal_width]
        score_setosa = l_s * w_s * p_setosa
        
        l_v = p_len_vir[petal_length]
        w_v = p_wid_vir[petal_width]
        score_vir = l_v * w_v * p_vir
        
        # Chia cột để hiển thị chữ và biểu đồ song song
        col_text, col_chart = st.columns([1.5, 1])
        
        with col_text:
            st.markdown("**Khả năng mẫu thuộc lớp Setosa:**")
            st.latex(rf"P(X|Setosa) \times P(Setosa) = {l_s} \times {w_s} \times {p_setosa} = {score_setosa:.3f}")
            
            st.markdown("**Khả năng mẫu thuộc lớp Virginica:**")
            st.latex(rf"P(X|Virginica) \times P(Virginica) = {l_v} \times {w_v} \times {p_vir} = {score_vir:.3f}")
            
            st.subheader("2. Kết luận phân lớp:")
            if score_setosa > score_vir:
                st.success(f"Vì **{score_setosa:.3f} > {score_vir:.3f}**, hệ thống phân loại mẫu vào lớp **Setosa**.")
            elif score_vir > score_setosa:
                st.success(f"Vì **{score_vir:.3f} > {score_setosa:.3f}**, hệ thống phân loại mẫu vào lớp **Virginica**.")
            else:
                st.error("Xác suất bằng nhau hoặc xuất hiện Zero Frequency. Thuật toán không thể đưa ra quyết định.")
                
        with col_chart:
            # Trực quan hóa bằng biểu đồ cột
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.bar(['Setosa', 'Virginica'], [score_setosa, score_vir], color=['#2ca02c', '#d62728'])
            ax.set_ylabel('Xác suất')
            ax.set_title('So sánh xác suất MAP')
            
            # Căn chỉnh trục Y để đồ thị luôn đẹp mắt ngay cả khi xác suất bằng 0
            max_score = max(score_setosa, score_vir)
            ax.set_ylim(0, max_score + 0.05 if max_score > 0 else 0.1)
            
            plt.tight_layout()
            st.pyplot(fig)

elif menu == "Câu 2: Cây quyết định":
    st.header("Cây quyết định (ID3 - Information Gain)")
    st.markdown("Mô phỏng thuật toán chọn Nút gốc và dự đoán trực tiếp dựa trên dữ liệu thời tiết.")
    
    X_train = np.array([[0, 1], [0, 0], [1, 0], [1, 1], [2, 0], [2, 1]])
    y_train = np.array([0, 1, 1, 0, 1, 1])
    
    clf = DecisionTreeClassifier(criterion='entropy', max_depth=2, random_state=42)
    clf.fit(X_train, y_train)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Tương tác dự đoán:")
        troi_input = st.selectbox("Chọn thời tiết (Trời):", ["Nắng", "Mưa", "Mây"])
        gio_input = st.selectbox("Chọn sức gió (Gió):", ["Yếu", "Mạnh"])
        
        if st.button("Dự đoán"):
            map_troi = {"Nắng": 0, "Mưa": 1, "Mây": 2}
            map_gio = {"Yếu": 0, "Mạnh": 1}
            X_test = np.array([[map_troi[troi_input], map_gio[gio_input]]])
            
            prediction = clf.predict(X_test)
            if prediction[0] == 1:
                st.success("Kết luận: Hệ thống dự đoán **CÓ** chơi tennis.")
            else:
                st.error("Kết luận: Hệ thống dự đoán **KHÔNG** chơi tennis.")
                
        st.markdown("---")
        st.subheader("Tính toán Information Gain:")
        st.latex(r"H(S) \approx 0.918")
        st.latex(r"IG(S, Gió) \approx 0.459")
        st.latex(r"IG(S, Trời) \approx 0.251")
        st.info("Vì **IG(S, Gió) > IG(S, Trời)**, thuộc tính 'Gió' là Nút gốc phân nhánh quan trọng nhất.")
        
    with col2:
        st.subheader("2. Trực quan hóa Cây quyết định:")
        fig, ax = plt.subplots(figsize=(7, 5))
        plot_tree(clf, feature_names=['Trời', 'Gió'], class_names=['Không', 'Có'], 
                  filled=True, ax=ax, impurity=True, fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)

elif menu == "Câu 3: DBSCAN":
    st.header("Gom cụm không gian mật độ DBSCAN")
    st.markdown("Mô phỏng thuật toán phân tích không gian với các tham số từ bài thi.")
    
    eps = 2.0
    min_samples = 3
    
    col1, col2 = st.columns([1, 2.5])
    with col1:
        st.subheader("1. Tham số & Dữ liệu:")
        st.write(f"- Bán kính lân cận ($\epsilon$): **{eps}**")
        st.write(f"- Điểm tối thiểu (MinPts): **{min_samples}**")
        
        st.markdown("""
        **Tọa độ tập dữ liệu:**
        - Nhóm 1: P1(1,1), P2(2,1), P3(2,2), P4(1,2)
        - Nhóm 2: P5(8,8), P6(9,8), P7(8,9)
        - Nhóm 3: P8(15,15)
        """)
        st.success("Hệ thống nhận diện: P1 đến P7 là điểm cốt lõi (Core points), riêng P8 là điểm nhiễu (Noise).")
        
    with col2:
        st.subheader("2. Trực quan hóa kết quả gom cụm:")
        
        X = np.array([
            [1, 1], [2, 1], [2, 2], [1, 2],
            [8, 8], [9, 8], [8, 9],
            [15, 15]
        ])
        labels_text = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8']
        
        db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
        labels = db.labels_
        
        fig, ax = plt.subplots(figsize=(8, 6))
        unique_labels = set(labels)
        colors = [plt.cm.Set1(each) for each in np.linspace(0, 1, len(unique_labels))]
        
        for k, col in zip(unique_labels, colors):
            if k == -1:
                col = [0, 0, 0, 1]
                marker = 'x'
                label_name = "Nhiễu (Noise)"
            else:
                marker = 'o'
                label_name = f"Cụm {k+1}"
                
            class_member_mask = (labels == k)
            xy = X[class_member_mask]
            
            ax.plot(xy[:, 0], xy[:, 1], marker, markerfacecolor=tuple(col),
                    markeredgecolor='k', markersize=10, label=label_name, linestyle='None')
            
            for point in xy:
                circle = plt.Circle((point[0], point[1]), eps, color=col, fill=False, linestyle='--', alpha=0.4)
                ax.add_patch(circle)
                
        for i, txt in enumerate(labels_text):
            ax.annotate(txt, (X[i, 0], X[i, 1]), xytext=(7, 7), textcoords='offset points', fontsize=10, fontweight='bold')
            
        ax.set_title(f"Bản đồ phân cụm DBSCAN (Epsilon={eps})")
        ax.set_xlabel("Trục X")
        ax.set_ylabel("Trục Y")
        ax.set_xlim(-2, 18)
        ax.set_ylim(-2, 18)
        ax.legend()
        ax.grid(True, linestyle=':', alpha=0.6)
        
        plt.tight_layout()
        st.pyplot(fig)

elif menu == "Câu 4: PCA":
    st.header("Giảm chiều dữ liệu PCA")
    st.markdown("Mô phỏng quá trình tâm hóa, tìm thành phần chính (PC1) và phép chiếu hình học.")
    
    col1, col2 = st.columns([1, 1.2])
    
    with col1:
        st.subheader("1. Các bước tính toán cốt lõi:")
        st.write("**Ma trận hiệp phương sai C:**")
        st.latex(r"C = \begin{bmatrix} 2.5 & -0.5 \\ -0.5 & 2.5 \end{bmatrix}")
        
        st.write("**Trị riêng (Eigenvalues):**")
        st.latex(r"\lambda_1 = 3.0 \quad (PC1)")
        st.latex(r"\lambda_2 = 2.0 \quad (PC2)")
        
        st.write("**Vector riêng (PC1):**")
        st.latex(r"v_1 \approx \begin{bmatrix} 0.707 \\ -0.707 \end{bmatrix}")
        
        st.write("**Tỷ lệ phương sai giữ lại:**")
        st.latex(r"\frac{3.0}{3.0 + 2.0} = 60\%")
        
        st.info("Đồ thị bên cạnh giúp thấy được trực quan lý do PC1 trở thành trục đại diện tốt nhất, vì nó giữ lại được độ phân tán (phương sai) lớn nhất của dữ liệu.")
        
    with col2:
        st.subheader("2. Trực quan hóa phép chiếu PCA:")
        
        X = np.array([4, 2, 1, 5, 3])
        Y = np.array([1, 5, 3, 4, 2])
        
        mean_x, mean_y = np.mean(X), np.mean(Y)
        v1_x, v1_y = 0.70710678, -0.70710678
        
        fig, ax = plt.subplots(figsize=(6, 6))
        
        ax.scatter(X, Y, color='blue', s=80, label='Dữ liệu gốc', zorder=3)
        ax.scatter(mean_x, mean_y, color='red', s=100, marker='X', label='Tâm (Mean)', zorder=4)
        
        x_vals = np.array([0, 6])
        y_vals = -1 * (x_vals - 3) + 3
        ax.plot(x_vals, y_vals, color='green', linestyle='-', linewidth=2, label='Trục PC1')
        
        for i in range(len(X)):
            dx, dy = X[i] - mean_x, Y[i] - mean_y
            Z1 = dx * v1_x + dy * v1_y
            
            proj_x = mean_x + Z1 * v1_x
            proj_y = mean_y + Z1 * v1_y
            
            ax.scatter(proj_x, proj_y, color='orange', s=60, zorder=3)
            ax.plot([X[i], proj_x], [Y[i], proj_y], color='gray', linestyle='--', alpha=0.7, zorder=2)
        
        ax.set_aspect('equal')
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 6)
        ax.set_xlabel("Trục X")
        ax.set_ylabel("Trục Y")
        ax.set_title("Mô phỏng phép chiếu vuông góc xuống PC1")
        ax.legend()
        ax.grid(True, linestyle=':', alpha=0.6)
        
        plt.tight_layout()
        st.pyplot(fig)

st.sidebar.markdown("---")
st.sidebar.text("Học viên: Khưu Thành Tài")
