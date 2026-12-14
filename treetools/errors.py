class PhyloError(Exception):
    """Lỗi có mã. Chương trình báo lỗi, không tự sửa dữ liệu."""
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message
