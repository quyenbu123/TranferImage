import os
import shutil
import glob

def move_clean_files(src_dir: str, dest_dir: str):
    """
    Lấy các tệp ảnh có đuôi '_clean' từ thư mục src_dir và chuyển chúng sang thư mục dest_dir.
    """
    # Kiểm tra nếu thư mục đích không tồn tại, nếu không thì tạo thư mục
    os.makedirs(dest_dir, exist_ok=True)

    # Lấy danh sách các tệp ảnh có đuôi '_clean' từ thư mục nguồn
    clean_files = glob.glob(os.path.join(src_dir, '*_clean*.png'))

    # Di chuyển các tệp này vào thư mục đích
    for file_path in clean_files:
        file_name = os.path.basename(file_path)
        dest_path = os.path.join(dest_dir, file_name)
        shutil.move(file_path, dest_path)
        print(f"Đã di chuyển {file_name} từ {src_dir} đến {dest_dir}")

if __name__ == '__main__':
    # Đường dẫn thư mục nguồn và đích
    src_folder = 'out_detect'
    dest_folder = 'final'

    # Chạy hàm di chuyển tệp
    move_clean_files(src_folder, dest_folder)
