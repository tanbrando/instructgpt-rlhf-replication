import React, { useEffect, useState } from "react";
import { fetchSamples } from "../api/client";
import type { BenchmarkSampleSummary } from "../types/api";

interface BenchmarkExplorerProps {
  onSelectSample: (sampleId: string) => void;
}

const PAGE_SIZE = 20;

export const BenchmarkExplorer: React.FC<BenchmarkExplorerProps> = ({
  onSelectSample,
}) => {
  const [category, setCategory] = useState("all");
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);

  const [items, setItems] = useState<BenchmarkSampleSummary[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    fetchSamples({
      category: category === "all" ? undefined : category,
      search: search.trim() || undefined,
      limit: PAGE_SIZE,
      offset,
    })
      .then((res) => {
        if (!active) return;
        setItems(res.items);
        setCategories(res.categories);
        setTotal(res.total);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Không thể tải danh sách mẫu.");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [category, search, offset]);

  const handleCategoryChange = (value: string) => {
    setCategory(value);
    setOffset(0);
  };

  const handleSearchChange = (value: string) => {
    setSearch(value);
    setOffset(0);
  };

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;

  return (
    <section>
      <div className="hero-greeting">
        <h1>Kho 300 mẫu Benchmark (Dolly-15k Test Set)</h1>
        <p>
          Tìm kiếm và lọc theo nhóm tác vụ, sau đó chọn bất kỳ mẫu nào để xem đối chiếu toàn bộ
          phản hồi của các mô hình RLHF và câu trả lời chuẩn (Reference).
        </p>
      </div>

      <div className="toolbar-row">
        <input
          type="search"
          className="text-input"
          value={search}
          onChange={(e) => handleSearchChange(e.target.value)}
          placeholder="Tìm theo từ khóa câu hỏi hoặc ID mẫu..."
          aria-label="Tìm kiếm mẫu benchmark"
        />

        <select
          className="select-input"
          value={category}
          onChange={(e) => handleCategoryChange(e.target.value)}
          aria-label="Lọc danh mục"
        >
          <option value="all">Tất cả danh mục</option>
          {categories.map((cat) => (
            <option key={cat} value={cat}>
              {cat}
            </option>
          ))}
        </select>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <p>{error}</p>
        </div>
      )}

      <div className="data-table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Danh mục</th>
              <th>Câu hỏi / Chỉ dẫn</th>
              <th>Thao tác</th>
            </tr>
          </thead>
          <tbody>
            {loading ? (
              <tr>
                <td colSpan={4}>Đang tải danh sách mẫu...</td>
              </tr>
            ) : items.length === 0 ? (
              <tr>
                <td colSpan={4}>Không tìm thấy mẫu nào phù hợp bộ lọc hiện tại.</td>
              </tr>
            ) : (
              items.map((item) => (
                <tr key={item.id}>
                  <td>#{item.id}</td>
                  <td>
                    <span className="metric-pill pill-neutral">{item.category}</span>
                  </td>
                  <td>
                    <div>{item.query_preview}</div>
                    {item.context_preview && (
                      <div className="resp-sub">Context: {item.context_preview}</div>
                    )}
                  </td>
                  <td>
                    <button
                      type="button"
                      className="secondary-btn"
                      onClick={() => onSelectSample(item.id)}
                    >
                      So sánh mẫu này
                    </button>
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      <div className="pagination-row">
        <span>
          Hiển thị {items.length} / {total} mẫu (Trang {currentPage}/{totalPages})
        </span>
        <div className="composer-toggles">
          <button
            type="button"
            className="secondary-btn"
            disabled={offset === 0}
            onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
          >
            Trang trước
          </button>
          <button
            type="button"
            className="secondary-btn"
            disabled={offset + PAGE_SIZE >= total}
            onClick={() => setOffset(offset + PAGE_SIZE)}
          >
            Trang sau
          </button>
        </div>
      </div>
    </section>
  );
};
