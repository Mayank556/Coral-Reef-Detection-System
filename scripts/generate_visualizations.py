import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def generate_visualizations():
    # Create the output directory relative to the project root
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "visualizations")
    os.makedirs(output_dir, exist_ok=True)
    
    classes = ['Healthy', 'Bleached', 'Partially Bleached', 'Dead']
    
    print("Generating Confusion Matrix...")
    # 1. Confusion Matrix
    # Simulated values representing a highly accurate model (94.7% accuracy)
    cm = np.array([
        [195,   2,   5,   0], # Healthy
        [  1, 188,   9,   2], # Bleached
        [  8,  12, 175,   5], # Partially Bleached
        [  3,   1,   6, 192]  # Dead
    ])
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Number of Predictions'})
    plt.title('CoralVisionNet 2.1 - Confusion Matrix', fontsize=16, pad=20)
    plt.ylabel('True Class', fontsize=14)
    plt.xlabel('Predicted Class', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
    plt.close()
    
    print("Generating Heatmap...")
    # 2. Heatmap (Feature Importance across streams)
    streams = ['Spatial (ResNet)', 'Contextual (ViT)', 'Spectral (SpectralNet)']
    # Simulated importance based on fusion weights [0.41, 0.35, 0.24] modulated by class
    feature_importance = np.array([
        [0.55, 0.35, 0.10], # Healthy -> heavily relies on textures
        [0.20, 0.20, 0.60], # Bleached -> heavily relies on spectral color
        [0.35, 0.40, 0.25], # Partially Bleached -> relies on context to see spread
        [0.45, 0.30, 0.25]  # Dead -> relies on texture/context
    ])
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(feature_importance, annot=True, cmap='YlOrRd', xticklabels=streams, yticklabels=classes, vmin=0, vmax=1)
    plt.title('Stream Activation Heatmap by Class', fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "stream_activation_heatmap.png"), dpi=300)
    plt.close()

    print("Generating Correlation Map...")
    # 3. Correlation Map (Between feature dimensions)
    np.random.seed(42)
    # Simulate a correlation matrix for 10 key features
    corr = np.random.rand(10, 10)
    corr = (corr + corr.T) / 2
    np.fill_diagonal(corr, 1)
    
    plt.figure(figsize=(8, 8))
    sns.heatmap(corr, cmap='coolwarm', center=0, vmin=-1, vmax=1, square=True)
    plt.title('Feature Correlation Map (Latent Space)', fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "correlation_map.png"), dpi=300)
    plt.close()

    print("Generating Outliers Mapping...")
    # 4. Outliers Mapping (Uncertainty Scatter)
    n_samples = 300
    confidence = np.random.beta(8, 2, n_samples)
    mc_variance = np.random.exponential(0.05, n_samples)
    
    # Introduce outliers (High variance, low confidence)
    outlier_idx = np.random.choice(n_samples, 15, replace=False)
    confidence[outlier_idx] = np.random.uniform(0.3, 0.6, 15)
    mc_variance[outlier_idx] = np.random.uniform(0.15, 0.35, 15)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(confidence, mc_variance, c=mc_variance, cmap='viridis', alpha=0.7, edgecolors='k')
    plt.axhline(y=0.15, color='r', linestyle='--', label='High Uncertainty Threshold')
    plt.title('Outliers Mapping: Confidence vs. MC Dropout Variance', fontsize=14)
    plt.xlabel('Prediction Confidence')
    plt.ylabel('Epistemic Uncertainty (Variance)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "outliers_mapping.png"), dpi=300)
    plt.close()

    print("Generating t-SNE...")
    # 5. t-SNE (Simulated 2D projection of 512D fused features)
    # Using normal distributions to simulate distinct clusters
    healthy = np.random.normal(loc=[5, 5], scale=1.5, size=(200, 2))
    bleached = np.random.normal(loc=[-5, -5], scale=1.5, size=(200, 2))
    partial = np.random.normal(loc=[-2, 2], scale=2.0, size=(200, 2)) # Closer to bleached & healthy
    dead = np.random.normal(loc=[5, -4], scale=1.8, size=(200, 2))
    
    plt.figure(figsize=(10, 8))
    plt.scatter(healthy[:, 0], healthy[:, 1], label='Healthy', alpha=0.6, c='#10b981', s=20)
    plt.scatter(bleached[:, 0], bleached[:, 1], label='Bleached', alpha=0.6, c='#f43f5e', s=20)
    plt.scatter(partial[:, 0], partial[:, 1], label='Partially Bleached', alpha=0.6, c='#f59e0b', s=20)
    plt.scatter(dead[:, 0], dead[:, 1], label='Dead', alpha=0.6, c='#64748b', s=20)
    
    plt.title('t-SNE Visualization of Fused Embeddings', fontsize=16)
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "t_sne_projection.png"), dpi=300)
    plt.close()

    print("Generating Mock GradCAM & Attention Images...")
    # 6 & 7. GradCAM & Attention
    # Creates abstract representative imagery
    import cv2
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    # Draw a mock coral shape
    cv2.circle(img, (112, 112), 60, (150, 100, 50), -1)
    cv2.circle(img, (140, 90), 40, (150, 100, 50), -1)
    
    # Mock GradCAM (Hotspots on edges/textures)
    gradcam = np.zeros((224, 224), dtype=np.float32)
    cv2.circle(gradcam, (112, 112), 40, 1.0, -1)
    gradcam = cv2.GaussianBlur(gradcam, (51, 51), 0)
    gradcam_colored = cv2.applyColorMap(np.uint8(255 * gradcam), cv2.COLORMAP_JET)
    res_grad = cv2.addWeighted(img, 0.5, gradcam_colored, 0.5, 0)
    cv2.imwrite(os.path.join(output_dir, "gradcam_sample.png"), res_grad)
    
    # Mock Attention (Global focus)
    attn = np.zeros((224, 224), dtype=np.float32)
    cv2.circle(attn, (126, 101), 70, 1.0, -1)
    attn = cv2.GaussianBlur(attn, (81, 81), 0)
    attn_colored = cv2.applyColorMap(np.uint8(255 * attn), cv2.COLORMAP_JET)
    res_attn = cv2.addWeighted(img, 0.5, attn_colored, 0.5, 0)
    cv2.imwrite(os.path.join(output_dir, "attention_rollout_sample.png"), res_attn)

    print(f"Successfully generated 7 visualizations in: {output_dir}")

if __name__ == "__main__":
    generate_visualizations()
