import cv2
import numpy as np
from matplotlib import pyplot as plt
import os


def unsharp_mask(image, kernel_size=(5, 5), sigma=1.0, amount=1.5, threshold=0):
    """
    Apply unsharp mask to sharpen an image
    
    Args:
        image: Input image
        kernel_size: Size of Gaussian kernel for blurring
        sigma: Standard deviation for Gaussian kernel
        amount: Strength of sharpening (1.0-2.0 recommended)
        threshold: Minimum brightness change required to sharpen
    
    Returns:
        Sharpened image
    """
    # Create a blurred version of the image
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)
    
    # Calculate the difference (unsharp mask)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    
    # Apply threshold if specified
    if threshold > 0:
        low_contrast_mask = np.abs(image - blurred) < threshold
        np.copyto(sharpened, image, where=low_contrast_mask)
    
    return sharpened


def sharpen_flower_image(image_path, output_path='enhanced_flower.jpg'):
    """
    Sharpen a blurry flower image using unsharp mask technique
    
    Args:
        image_path: Path to the input flower image
        output_path: Path to save the enhanced image
    """
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found!")
        print(f"Current directory: {os.getcwd()}")
        return None
    
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image from {image_path}")
        return None
    
    print(f"✓ Successfully loaded image: {image_path}")
    print(f"  Image size: {img.shape[1]}x{img.shape[0]} pixels")
    
    # Convert BGR to RGB for display
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Apply unsharp mask sharpening
    print("\nApplying unsharp mask sharpening...")
    
    # Apply different levels of sharpening
    mild_sharp = unsharp_mask(img, kernel_size=(5, 5), sigma=1.0, amount=1.0)
    medium_sharp = unsharp_mask(img, kernel_size=(5, 5), sigma=1.5, amount=1.5)
    strong_sharp = unsharp_mask(img, kernel_size=(5, 5), sigma=1.0, amount=2.0)
    
    # Advanced: LAB color space sharpening (better color preservation)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_sharpened = unsharp_mask(l, kernel_size=(5, 5), sigma=1.0, amount=1.5)
    lab_sharpened = cv2.merge([l_sharpened, a, b])
    advanced_sharp = cv2.cvtColor(lab_sharpened, cv2.COLOR_LAB2BGR)
    
    # Convert all to RGB for display
    mild_sharp_rgb = cv2.cvtColor(mild_sharp, cv2.COLOR_BGR2RGB)
    medium_sharp_rgb = cv2.cvtColor(medium_sharp, cv2.COLOR_BGR2RGB)
    strong_sharp_rgb = cv2.cvtColor(strong_sharp, cv2.COLOR_BGR2RGB)
    advanced_sharp_rgb = cv2.cvtColor(advanced_sharp, cv2.COLOR_BGR2RGB)
    
    # Display results
    fig = plt.figure(figsize=(16, 12))
    fig.suptitle('Flower Image Sharpening - Unsharp Mask Technique', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Original
    plt.subplot(2, 3, 1)
    plt.imshow(img_rgb)
    plt.title('Original (Blurry)', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    # Mild sharpening
    plt.subplot(2, 3, 2)
    plt.imshow(mild_sharp_rgb)
    plt.title('Mild Sharpening\n(Amount=1.0, Sigma=1.0)', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    # Medium sharpening
    plt.subplot(2, 3, 3)
    plt.imshow(medium_sharp_rgb)
    plt.title('Medium Sharpening ⭐\n(Amount=1.5, Sigma=1.5)', fontsize=12, fontweight='bold', color='green')
    plt.axis('off')
    
    # Strong sharpening
    plt.subplot(2, 3, 4)
    plt.imshow(strong_sharp_rgb)
    plt.title('Strong Sharpening\n(Amount=2.0, Sigma=1.0)', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    # Advanced (LAB color space)
    plt.subplot(2, 3, 5)
    plt.imshow(advanced_sharp_rgb)
    plt.title('Advanced Method\n(LAB Color Space)', fontsize=12, fontweight='bold')
    plt.axis('off')
    
    # Comparison zoom (center crop)
    h, w = img_rgb.shape[:2]
    crop_size = min(h, w) // 3
    y1, y2 = h//2 - crop_size//2, h//2 + crop_size//2
    x1, x2 = w//2 - crop_size//2, w//2 + crop_size//2
    
    # Create side-by-side comparison
    comparison = np.hstack([
        img_rgb[y1:y2, x1:x2],
        medium_sharp_rgb[y1:y2, x1:x2]
    ])
    
    plt.subplot(2, 3, 6)
    plt.imshow(comparison)
    plt.title('Detail Comparison\nOriginal (Left) | Enhanced (Right)', 
              fontsize=12, fontweight='bold')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('sharpening_comparison.jpg', dpi=150, bbox_inches='tight')
    print("✓ Comparison saved as: sharpening_comparison.jpg")
    plt.show()
    
    # Save the enhanced result (medium sharpening - best balance)
    cv2.imwrite(output_path, medium_sharp)
    print(f"✓ Enhanced image saved as: {output_path}")
    
    # Also save the advanced version
    advanced_output = output_path.replace('.jpg', '_advanced.jpg')
    cv2.imwrite(advanced_output, advanced_sharp)
    print(f"✓ Advanced enhanced image saved as: {advanced_output}")
    
    # Calculate and display image quality metrics
    print("\n" + "="*60)
    print("IMAGE ENHANCEMENT METRICS")
    print("="*60)
    print(f"Original Image Shape: {img.shape}")
    print(f"Enhanced Image Shape: {medium_sharp.shape}")
    print(f"Sharpening Parameters: Amount=1.5, Sigma=1.5, Kernel=5x5")
    print("="*60)
    
    return medium_sharp, advanced_sharp


def batch_sharpen_flowers(input_folder='image_file', output_folder='enhanced_output'):
    """
    Sharpen multiple flower images in a folder
    
    Args:
        input_folder: Folder containing flower images
        output_folder: Folder to save enhanced images
    """
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"✓ Created output folder: {output_folder}")
    
    # Supported image formats
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
    
    # Get all image files
    if not os.path.exists(input_folder):
        print(f"Error: Input folder '{input_folder}' not found!")
        return
    
    image_files = [f for f in os.listdir(input_folder) 
                   if os.path.splitext(f)[1].lower() in image_extensions]
    
    if not image_files:
        print(f"No image files found in {input_folder}")
        return
    
    print(f"\n{'='*60}")
    print(f"BATCH PROCESSING: Found {len(image_files)} images")
    print("="*60)
    
    for i, filename in enumerate(image_files, 1):
        input_path = os.path.join(input_folder, filename)
        output_filename = f"enhanced_{filename}"
        output_path = os.path.join(output_folder, output_filename)
        
        print(f"\n[{i}/{len(image_files)}] Processing: {filename}")
        
        # Read and sharpen
        img = cv2.imread(input_path)
        if img is not None:
            sharpened = unsharp_mask(img, kernel_size=(5, 5), sigma=1.5, amount=1.5)
            cv2.imwrite(output_path, sharpened)
            print(f"  ✓ Saved: {output_path}")
        else:
            print(f"  ✗ Failed to load: {filename}")
    
    print(f"\n{'='*60}")
    print(f"✓ Batch processing complete!")
    print(f"  Output folder: {output_folder}")
    print("="*60)


def main():
    print("="*60)
    print("  FLOWER IMAGE SHARPENING - UNSHARP MASK TECHNIQUE")
    print("="*60)
    print("\nDomain: Photography")
    print("Object: Flower")
    print("Technique: Unsharp Mask")
    print("Output: Enhanced Image")
    print("="*60)
    
    # Set your image path here
    image_path = r'image_file\flower.jpg'
    
    # Try alternative paths if not found
    if not os.path.exists(image_path):
        possible_paths = [
            r'flower.jpg',
            r'image_file\flower.jpg',
            r'images\flower.jpg',
            r'IMAGE_FILE\flower.jpg',
        ]
        
        print(f"\nSearching for flower image...")
        found = False
        
        for path in possible_paths:
            if os.path.exists(path):
                print(f"✓ Found image at: {path}")
                image_path = path
                found = True
                break
        
        if not found:
            print("\n❌ Could not find flower image!")
            print(f"Current directory: {os.getcwd()}")
            print("\nPlease place your flower image in one of these locations:")
            for path in possible_paths:
                print(f"  - {path}")
            print("\nExpected directory structure:")
            print("C:\\text_detectionn\\")
            print("├── sharpen_flower.py")
            print("└── image_file\\")
            print("    └── flower.jpg")
            return
    
    # Sharpen the flower image
    print(f"\nProcessing image: {image_path}")
    result = sharpen_flower_image(image_path, output_path='enhanced_flower.jpg')
    
    if result is not None:
        print("\n" + "="*60)
        print("✓ SUCCESS! Flower image enhancement complete!")
        print("="*60)
        print("\nOutput files generated:")
        print("  1. enhanced_flower.jpg - Medium sharpening (recommended)")
        print("  2. enhanced_flower_advanced.jpg - LAB color space method")
        print("  3. sharpening_comparison.jpg - Visual comparison")
        print("="*60)
        
        # Ask if user wants batch processing
        print("\n💡 TIP: To enhance multiple images, use:")
        print("   batch_sharpen_flowers('image_file', 'enhanced_output')")


if __name__ == "__main__":
    main()