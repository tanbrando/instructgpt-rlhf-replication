# Hướng dẫn Quy trình Git & Cộng tác (Git Workflow)

Quy trình này đảm bảo lịch sử commit trên GitHub minh bạch theo từng thành viên, tránh xung đột mã nguồn và không đẩy nhầm file nặng hay khóa bảo mật lên repository.

---

## 1. Thiết lập Ban đầu

```bash
git clone https://github.com/tanbrando/instructgpt-rlhf-replication.git
cd instructgpt-rlhf-replication

# Kiểm tra thông tin tác giả commit (khớp tài khoản GitHub cá nhân)
git config user.name "Họ Tên Của Bạn"
git config user.email "email-github-cua-ban@example.com"
```

---

## 2. Quy ước Đặt tên Nhánh (Branch Naming)

Không push trực tiếp tính năng đang dở lên `main`. Mỗi hạng mục tạo nhánh theo cấu trúc `<loại>/<mô-tả-ngắn>` bằng chữ thường, phân tách bằng dấu gạch ngang:

- `feat/gamma-sweep-and-eval` — Thực nghiệm quét $\gamma$ và mở rộng pipeline đánh giá.
- `feat/truthfulqa-eval` — Cài đặt module đánh giá TruthfulQA MC1/MC2.
- `feat/gemini-llm-judge` — Cài đặt bộ chấm chéo Gemini LLM-as-a-Judge.
- `feat/lc-ppo-ptx` — Cài đặt Soft Band Length Penalty cho `LC-PPO-ptx`.
- `feat/modal-gradio-demo` — Triển khai endpoint Modal và giao diện Gradio.
- `docs/<chu-de>` — Cập nhật tài liệu, bảng kết quả, biểu đồ.
- `fix/<mo-ta-loi>` — Sửa lỗi logic hoặc test.

```bash
# Luôn đồng bộ main mới nhất trước khi tách nhánh
git checkout main
git pull origin main
git checkout -b feat/ten-hang-muc
```

---

## 3. Quy chuẩn Commit Message (Conventional Commits)

Sử dụng định dạng `<type>(<scope>): <mô tả ngắn gọn bằng động từ nguyên mẫu>`:

| Tiền tố (`type`) | Mục đích | Ví dụ |
|---|---|---|
| `feat` | Thêm tính năng hoặc mô-đun thực nghiệm mới | `feat(ppo): add soft-band length penalty with unit tests` |
| `fix` | Sửa lỗi mã nguồn hoặc pipeline | `fix(eval): handle zero-variance case in fleiss kappa` |
| `docs` | Cập nhật tài liệu Markdown, hướng dẫn, bảng kết quả | `docs(experiments): update gamma sweep metrics and Kaggle links` |
| `test` | Bổ sung hoặc chỉnh sửa kiểm thử đơn vị | `test(judge): cover position-swapping disagreement cases` |
| `chore` | Cấu hình, dọn dẹp repo, cập nhật manifest | `chore(config): register lc_ppo_ptx public Kaggle slug` |

**Lưu ý**: Commit theo từng bước hoàn chỉnh, nhỏ gọn để lịch sử phát triển phản ánh rõ tiến trình đóng góp của từng thành viên.

---

## 4. Quy trình Pull Request (PR) & Review

1. Trước khi push nhánh, chạy toàn bộ kiểm thử cục bộ:
   ```bash
   python -m unittest discover -s tests -v
   ```
2. Kiểm tra danh sách file thay đổi để chắc chắn **không lọt file trọng số, dataset hoặc `.env`**:
   ```bash
   git status
   ```
3. Push nhánh và mở Pull Request nhắm vào `main`:
   ```bash
   git push -u origin feat/ten-hang-muc
   ```
4. Mô tả rõ trong PR: hạng mục thực hiện, kết quả chạy test, và link Kaggle Dataset/Notebook (nếu là PR thực nghiệm). Nhờ thành viên còn lại (hoặc Tấn) review rồi merge bằng **Squash and merge** hoặc **Create a merge commit** (giữ lịch sử commit rõ ràng).

---

## 5. Xử lý Notebook (`.ipynb`) & File Lớn

- **Tuyệt đối không** sửa các file trong `notebooks/baseline/` — giữ nguyên làm mốc tham chiếu Giai đoạn 1. Mọi notebook mới đặt trong `notebooks/extended/`.
- **Không commit file > 100 MB**: Các đuôi `*.safetensors`, `*.bin`, `*.pt`, `*.parquet`, `*.zip` đã bị chặn trong `.gitignore`. Trọng số và dữ liệu phải đẩy lên **Kaggle Datasets (Public)** và chỉ cập nhật đường dẫn vào `configs/artifacts_manifest.json` + [docs/experiments/artifacts-registry.md](../experiments/artifacts-registry.md).
- **Không commit khóa bí mật**: Chỉ sao chép `.env.example` thành `.env` tại máy cục bộ (`.env` đã nằm trong `.gitignore`).
