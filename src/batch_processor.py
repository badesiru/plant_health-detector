"""
Batch Processor - Multi-Color Space Comparison
===============================================
Processes images with both HSV and YCbCr methods for comparison.

Authors: Aarushi Sinha & Siri Rao
Course: Digital Image Processing
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import csv

from plant_health_detector import PlantHealthDetector


def process_batch(images_dir="../images", output_dir="../output"):
    """Process all images with both HSV and YCbCr methods."""
    images_path = Path(images_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.JPEG", "*.PNG"]
    image_files = []
    for ext in extensions:
        image_files.extend(images_path.glob(ext))
    
    image_files = list(set(image_files))
    image_files.sort()
    
    if not image_files:
        print(f"No images found in {images_dir}")
        return []
    
    print(f"Found {len(image_files)} images to process")
    print("=" * 80)
    print(f"{'Image':<30} {'HSV Health':>12} {'HSV Disease':>12} {'YCbCr Health':>13} {'YCbCr Disease':>13}")
    print("=" * 80)
    
    detector = PlantHealthDetector()
    all_results = []
    
    for i, image_path in enumerate(image_files, 1):
        results = detector.analyze(image_path, save_output=True, output_dir=output_dir)
        
        if results:
            all_results.append(results)
            name = image_path.stem
            if len(name) > 28:
                name = name[:25] + "..."
            
            print(f"{name:<30} {results['hsv']['health_score']:>11}% {results['hsv']['disease_score']:>11}% "
                  f"{results['ycrcb']['health_score']:>12}% {results['ycrcb']['disease_score']:>12}%")
    
    print("=" * 80)
    
    if all_results:
        generate_comparison_report(all_results, output_path)
        create_method_comparison_figure(all_results, output_path)
        create_accuracy_comparison_chart(all_results, output_path)
    
    return all_results


def generate_comparison_report(results, output_path):
    """Generate CSV report comparing both methods."""
    report_file = output_path / "method_comparison_report.csv"
    
    with open(report_file, "w", newline="") as f:
        writer = csv.writer(f)
        
        writer.writerow([
            "Image",
            "HSV Health (%)", "HSV Disease (%)",
            "YCbCr Health (%)", "YCbCr Disease (%)",
            "Health Difference", "Disease Difference"
        ])
        
        for r in results:
            health_diff = r['hsv']['health_score'] - r['ycrcb']['health_score']
            disease_diff = r['hsv']['disease_score'] - r['ycrcb']['disease_score']
            
            writer.writerow([
                Path(r["image_path"]).name,
                r['hsv']['health_score'], r['hsv']['disease_score'],
                r['ycrcb']['health_score'], r['ycrcb']['disease_score'],
                round(health_diff, 2), round(disease_diff, 2)
            ])
        
        # Summary statistics
        writer.writerow([])
        writer.writerow(["SUMMARY STATISTICS"])
        
        hsv_health = [r['hsv']['health_score'] for r in results]
        hsv_disease = [r['hsv']['disease_score'] for r in results]
        ycrcb_health = [r['ycrcb']['health_score'] for r in results]
        ycrcb_disease = [r['ycrcb']['disease_score'] for r in results]
        
        writer.writerow([])
        writer.writerow(["HSV Method"])
        writer.writerow(["  Avg Health Score", f"{np.mean(hsv_health):.2f}%"])
        writer.writerow(["  Avg Disease Score", f"{np.mean(hsv_disease):.2f}%"])
        writer.writerow(["  Health Std Dev", f"{np.std(hsv_health):.2f}%"])
        
        writer.writerow([])
        writer.writerow(["YCbCr Method"])
        writer.writerow(["  Avg Health Score", f"{np.mean(ycrcb_health):.2f}%"])
        writer.writerow(["  Avg Disease Score", f"{np.mean(ycrcb_disease):.2f}%"])
        writer.writerow(["  Health Std Dev", f"{np.std(ycrcb_health):.2f}%"])
    
    print(f"Comparison report saved: {report_file}")


def create_method_comparison_figure(results, output_path, max_images=8):
    """Create figure showing side-by-side HSV vs YCbCr results."""
    results_subset = results[:max_images]
    n = len(results_subset)
    
    if n == 0:
        return
    
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n))
    
    if n == 1:
        axes = axes.reshape(1, -1)
    
    for i, result in enumerate(results_subset):
        name = Path(result['image_path']).stem
        if len(name) > 25:
            name = name[:22] + "..."
        
        hsv_viz = result['hsv']['visualization']
        ycrcb_viz = result['ycrcb']['visualization']
        processed = result['processed']
        
        axes[i, 0].imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
        axes[i, 0].set_title(f"{name}\nOriginal", fontsize=9)
        axes[i, 0].axis("off")
        
        axes[i, 1].imshow(cv2.cvtColor(hsv_viz, cv2.COLOR_BGR2RGB))
        axes[i, 1].set_title(f"HSV\nH:{result['hsv']['health_score']}% D:{result['hsv']['disease_score']}%", fontsize=9)
        axes[i, 1].axis("off")
        
        axes[i, 2].imshow(cv2.cvtColor(ycrcb_viz, cv2.COLOR_BGR2RGB))
        axes[i, 2].set_title(f"YCbCr\nH:{result['ycrcb']['health_score']}% D:{result['ycrcb']['disease_score']}%", fontsize=9)
        axes[i, 2].axis("off")
    
    plt.suptitle("HSV vs YCbCr Color Space Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    figure_file = output_path / "method_comparison_figure.png"
    plt.savefig(figure_file, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Method comparison figure saved: {figure_file}")


def create_accuracy_comparison_chart(results, output_path):
    """Create bar chart comparing HSV vs YCbCr health scores."""
    
    healthy_results = [r for r in results if 'healthy' in Path(r['image_path']).stem.lower()]
    diseased_results = [r for r in results if 'healthy' not in Path(r['image_path']).stem.lower()]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Chart 1: Average Health Scores by Category
    categories = ['Healthy Leaves', 'Diseased Leaves']
    
    hsv_healthy_avg = np.mean([r['hsv']['health_score'] for r in healthy_results]) if healthy_results else 0
    hsv_diseased_avg = np.mean([r['hsv']['health_score'] for r in diseased_results]) if diseased_results else 0
    ycrcb_healthy_avg = np.mean([r['ycrcb']['health_score'] for r in healthy_results]) if healthy_results else 0
    ycrcb_diseased_avg = np.mean([r['ycrcb']['health_score'] for r in diseased_results]) if diseased_results else 0
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = axes[0].bar(x - width/2, [hsv_healthy_avg, hsv_diseased_avg], width, label='HSV', color='steelblue')
    bars2 = axes[0].bar(x + width/2, [ycrcb_healthy_avg, ycrcb_diseased_avg], width, label='YCbCr', color='darkorange')
    
    axes[0].set_ylabel('Average Health Score (%)')
    axes[0].set_title('Health Score Comparison by Leaf Category')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories)
    axes[0].legend()
    axes[0].set_ylim(0, 100)
    
    for bar in bars1:
        height = bar.get_height()
        axes[0].annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        axes[0].annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    
    # Chart 2: Average Disease Detection by Category
    hsv_healthy_disease = np.mean([r['hsv']['disease_score'] for r in healthy_results]) if healthy_results else 0
    hsv_diseased_disease = np.mean([r['hsv']['disease_score'] for r in diseased_results]) if diseased_results else 0
    ycrcb_healthy_disease = np.mean([r['ycrcb']['disease_score'] for r in healthy_results]) if healthy_results else 0
    ycrcb_diseased_disease = np.mean([r['ycrcb']['disease_score'] for r in diseased_results]) if diseased_results else 0
    
    bars3 = axes[1].bar(x - width/2, [hsv_healthy_disease, hsv_diseased_disease], width, label='HSV', color='steelblue')
    bars4 = axes[1].bar(x + width/2, [ycrcb_healthy_disease, ycrcb_diseased_disease], width, label='YCbCr', color='darkorange')
    
    axes[1].set_ylabel('Average Disease Score (%)')
    axes[1].set_title('Disease Detection Comparison by Leaf Category')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories)
    axes[1].legend()
    
    for bar in bars3:
        height = bar.get_height()
        axes[1].annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    for bar in bars4:
        height = bar.get_height()
        axes[1].annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
    
    plt.suptitle("HSV vs YCbCr Method Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    chart_file = output_path / "accuracy_comparison_chart.png"
    plt.savefig(chart_file, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Accuracy comparison chart saved: {chart_file}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("METHOD COMPARISON SUMMARY")
    print("=" * 60)
    print(f"{'Metric':<30} {'HSV':>12} {'YCbCr':>12}")
    print("-" * 60)
    print(f"{'Healthy leaves - Avg Health':<30} {hsv_healthy_avg:>11.1f}% {ycrcb_healthy_avg:>11.1f}%")
    print(f"{'Diseased leaves - Avg Health':<30} {hsv_diseased_avg:>11.1f}% {ycrcb_diseased_avg:>11.1f}%")
    print(f"{'Healthy leaves - Avg Disease':<30} {hsv_healthy_disease:>11.1f}% {ycrcb_healthy_disease:>11.1f}%")
    print(f"{'Diseased leaves - Avg Disease':<30} {hsv_diseased_disease:>11.1f}% {ycrcb_diseased_disease:>11.1f}%")
    print("-" * 60)
    
    hsv_discrimination = hsv_healthy_avg - hsv_diseased_avg
    ycrcb_discrimination = ycrcb_healthy_avg - ycrcb_diseased_avg
    print(f"{'Health Score Discrimination':<30} {hsv_discrimination:>11.1f}% {ycrcb_discrimination:>11.1f}%")
    print("(Higher = better at distinguishing healthy from diseased)")
    print("=" * 60)


def create_detailed_pipeline_figure(image_path, output_dir="../output"):
    """Create detailed figure showing both processing pipelines."""
    detector = PlantHealthDetector()
    
    image = detector.load_image(image_path)
    if image is None:
        return
    
    processed = detector.preprocess(image)
    hsv = detector.convert_to_hsv(processed)
    ycrcb = detector.convert_to_ycrcb(processed)
    leaf_mask = detector.segment_leaf(processed)
    
    hsv_healthy = detector.segment_healthy_hsv(processed, leaf_mask)
    hsv_disease = detector.segment_disease_hsv(processed, leaf_mask)
    hsv_health, hsv_dis = detector.calculate_scores(hsv_healthy, hsv_disease, leaf_mask)
    
    ycrcb_healthy = detector.segment_healthy_ycrcb(processed, leaf_mask)
    ycrcb_disease = detector.segment_disease_ycrcb(processed, leaf_mask)
    ycrcb_health, ycrcb_dis = detector.calculate_scores(ycrcb_healthy, ycrcb_disease, leaf_mask)
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    
    # Row 1: Input processing
    axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("(a) Original Image")
    axes[0, 0].axis("off")
    
    axes[0, 1].imshow(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("(b) Preprocessed\n(Bilateral Filter)")
    axes[0, 1].axis("off")
    
    axes[0, 2].imshow(leaf_mask, cmap="gray")
    axes[0, 2].set_title("(c) Leaf Segmentation")
    axes[0, 2].axis("off")
    
    axes[0, 3].imshow(hsv[:, :, 0], cmap="hsv")
    axes[0, 3].set_title("(d) HSV Hue Channel")
    axes[0, 3].axis("off")
    
    # Row 2: HSV pipeline
    axes[1, 0].imshow(hsv[:, :, 1], cmap="gray")
    axes[1, 0].set_title("(e) HSV Saturation")
    axes[1, 0].axis("off")
    
    axes[1, 1].imshow(hsv_healthy, cmap="Greens")
    axes[1, 1].set_title(f"(f) HSV Healthy\n({hsv_health}%)")
    axes[1, 1].axis("off")
    
    axes[1, 2].imshow(hsv_disease, cmap="Reds")
    axes[1, 2].set_title(f"(g) HSV Disease\n({hsv_dis}%)")
    axes[1, 2].axis("off")
    
    hsv_combined = np.zeros((*hsv_healthy.shape, 3), dtype=np.uint8)
    hsv_combined[hsv_healthy > 0] = [0, 255, 0]
    hsv_combined[hsv_disease > 0] = [255, 0, 0]
    axes[1, 3].imshow(hsv_combined)
    axes[1, 3].set_title("(h) HSV Result")
    axes[1, 3].axis("off")
    
    # Row 3: YCbCr pipeline
    axes[2, 0].imshow(ycrcb[:, :, 2], cmap="RdYlGn_r")
    axes[2, 0].set_title("(i) YCbCr Cr Channel")
    axes[2, 0].axis("off")
    
    axes[2, 1].imshow(ycrcb_healthy, cmap="Greens")
    axes[2, 1].set_title(f"(j) YCbCr Healthy\n({ycrcb_health}%)")
    axes[2, 1].axis("off")
    
    axes[2, 2].imshow(ycrcb_disease, cmap="Reds")
    axes[2, 2].set_title(f"(k) YCbCr Disease\n({ycrcb_dis}%)")
    axes[2, 2].axis("off")
    
    ycrcb_combined = np.zeros((*ycrcb_healthy.shape, 3), dtype=np.uint8)
    ycrcb_combined[ycrcb_healthy > 0] = [0, 255, 0]
    ycrcb_combined[ycrcb_disease > 0] = [255, 0, 0]
    axes[2, 3].imshow(ycrcb_combined)
    axes[2, 3].set_title("(l) YCbCr Result")
    axes[2, 3].axis("off")
    
    plt.suptitle("Plant Health Detection Pipeline: HSV vs YCbCr Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    figure_file = output_path / f"{Path(image_path).stem}_pipeline_comparison.png"
    plt.savefig(figure_file, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Pipeline comparison figure saved: {figure_file}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--detailed":
        if len(sys.argv) > 2:
            create_detailed_pipeline_figure(sys.argv[2])
        else:
            print("Usage: python batch_processor.py --detailed <image_path>")
    else:
        process_batch()