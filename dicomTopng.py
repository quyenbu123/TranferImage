import pydicom
import numpy as np
from PIL import Image
import argparse
import os

def dicom_to_png(dicom_file, output_dir):
    # Đọc tệp DICOM
    dicom_data = pydicom.dcmread(dicom_file)
    
    # Kiểm tra nếu tệp DICOM có dữ liệu hình ảnh
    if 'PixelData' not in dicom_data:
        raise ValueError("DICOM file does not contain image data.")
    
    # Lấy dữ liệu pixel từ DICOM
    image_data = dicom_data.pixel_array
    
    # Chuyển đổi dữ liệu ảnh sang kiểu uint8 (nếu cần thiết)
    image_data = np.uint8(image_data / np.max(image_data) * 255)

    # Chuyển đổi dữ liệu ảnh thành định dạng PNG
    img = Image.fromarray(image_data)
    
    # Đặt tên cho tệp PNG
    png_filename = os.path.join(output_dir, os.path.basename(dicom_file).replace('.dcm', '.png'))
    
    # Lưu tệp PNG
    img.save(png_filename)
    print(f"File saved as {png_filename}")

def main():
    # Thiết lập tham số đầu vào
    parser = argparse.ArgumentParser(description="Convert DICOM to PNG.")
    parser.add_argument('--input', required=True, help="Input DICOM file or directory containing DICOM files.")
    parser.add_argument('--output', required=True, help="Output directory to save PNG files.")
    
    args = parser.parse_args()
    
    # Kiểm tra đầu vào
    input_path = args.input
    output_dir = args.output
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Xử lý tệp DICOM nếu là tệp đơn
    if os.path.isfile(input_path):
        dicom_to_png(input_path, output_dir)
    # Xử lý thư mục chứa nhiều tệp DICOM
    elif os.path.isdir(input_path):
        for file in os.listdir(input_path):
            if file.lower().endswith(".dcm"):
                dicom_file = os.path.join(input_path, file)
                dicom_to_png(dicom_file, output_dir)
    else:
        print("Invalid input path")

if __name__ == '__main__':
    main()
