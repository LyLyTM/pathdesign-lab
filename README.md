# pathdesign-lab — thiết kế ngược trong không gian đường đi, chính xác từng phân số

Mô phỏng chính xác quy mô nhỏ cơ chế của **Path-space inverse design over
rugged landscapes via differentiable path reweighting**
([arXiv:2612.35030](https://arxiv.org/abs/2612.35030), nộp 21/12/2026).
Chỉ đọc abstract nên đây là **tái dựng tường minh**, không phải tái lập
bài báo: cảnh quan 40 tham số và hạt hoạt động/không đối ứng được thay
bằng một chuỗi Markov nhỏ mà mọi đại lượng động học đều tính chính xác.

Ý tưởng cốt lõi của abstract: xác suất rẽ nhánh, thời gian chạm đầu
(first-passage) là tính chất của **tập hợp quỹ đạo**; vi phân từng quỹ
đạo riêng lẻ cho gradient bằng 0 (hàm chỉ thị hằng từng đoạn), nhưng vi
phân **trọng số thống kê** của mỗi quỹ đạo — path reweighting — cho
gradient đúng với mọi tham số hoá khả vi của động học. Abstract báo cáo
lái quỹ đạo vào giếng đích trên 98%, chia nhiều giếng theo tỉ lệ định
trước, và kết hợp transition interface sampling tăng tốc độ sự kiện
hiếm ba bậc độ lớn trong khi tái dùng một tập hợp quỹ đạo qua nhiều
bước tối ưu.

## Mô hình

- Chuỗi Markov: 1 trạng thái đầu, 2 trạng thái trung gian, 3 giếng hấp
  thụ. Mỗi cạnh có trọng số nền và vector đặc trưng nguyên
  `A_e ∈ {-1,0,1}^d`; trọng số cạnh là `b_e · exp(A_e·θ)`, chuẩn hoá
  theo cạnh ra. `d` lên tới 40 như cảnh quan trong abstract.
- Với hệ số nhân hữu tỉ `r_j = exp(θ_j)`, xác suất rẽ nhánh, MFPT và
  gradient score `dE[f]/dθ_j = E[f · score_j]` đều là `Fraction` chính
  xác, tính bằng DP theo trạng thái (gộp khối lượng xác suất và score
  có trọng số), đối chiếu với liệt kê toàn bộ đường đi ở horizon nhỏ.
- Thư viện chuẩn thuần; mô hình lấy mẫu ghi rõ seed và cỡ mẫu.

## Phát hiện chính (benchmark 8 bảng, ~28 giây)

- **Gradient score là chính xác, gradient quỹ đạo thì rỗng.** Baseline
  đối xứng cho rẽ nhánh đúng `1/4, 1/2, 1/4`, MFPT đúng `3,5`, gradient
  `dP(giếng 3)/dθ` tại `θ=0` là các phân số gọn
  `(-1/4, -3/16, 1/32, 5/16, 3/8, -9/32)`; ở θ tổng quát, gradient DP
  khớp sai phân hữu hạn trung tâm tới `5,5e-11`. Trong khi đó đạo hàm
  của chỉ thị "quỹ đạo này vào giếng 3" theo θ bằng 0 hầu khắp nơi —
  đúng điểm abstract nêu.
- **Lái vào giếng đích trên 98% dễ khi đủ tham số, khó khi ít.** Dưới
  ngân sách `||θ|| ≤ 1`: `d=2` chỉ đạt `P=0,319`, `d=6` đạt `0,874`,
  `d=24/40` đạt `0,986/0,984` — vượt mốc 98% của abstract ngay ở ngân
  sách 1. Ngân sách 2 thì mọi `d ≥ 6` đều trên `0,991`; `d=2` cần ngân
  sách 5 vẫn chỉ `0,812`. Số tham số mua được độ lái, nhưng bão hoà
  nhanh sau `d≈24`.
- **Chia giếng theo tỉ lệ định trước chính xác tới 1e-9, trừ khi
  momentum phá.** Gradient descent thuần (`d=12`) đạt 50/30/20, 90/5/5,
  10/10/80 và 1/3-1/3-1/3 với sai số tối đa `2,1e-9`, chuẩn θ chỉ
  `0,25–1,33`; tỉ lệ cực đoan 98/1/1 sai `3,4e-4`. Nhưng cùng bài toán
  90/5/5 với momentum `lr=0,5` **vọt lố thành 100/0/0** (`||θ||=8,13`):
  bộ tối ưu quen tay cho lái-một-giếng phá bài toán chia tỉ lệ.
- **Tái dùng một tập hợp quỹ đạo qua nhiều bước là thật, và ESS cho biết
  khi nào hết hạn.** Một ensemble 4.000 quỹ đạo tại `θ=0` tái trọng số
  dọc hướng lái: dịch chuyển 0,5 → ESS 2.090, ước lượng `P3` sai 0,0016,
  cos gradient ước lượng so gradient chính xác `1,000`; dịch 2,0 → ESS
  còn 639, cos `0,979`, sai số `P3` vẫn chỉ 0,0001. Ensemble dùng lại
  được xa hơn cảm tính, nhưng ESS sụp đơn điệu là đồng hồ báo hạn.
- **Sự kiện hiếm: gradient trực tiếp cần mẫu khổng lồ, ensemble lệch
  vừa phải thắng, lệch quá tay thua.** Giếng đích `P=0,00199`: ước lượng
  gradient từ mẫu trực tiếp có cos so gradient chính xác `0,915` ở
  `N=1.000` (1 hit), `0,976` ở 10.000, `0,999` ở 100.000. Tái trọng số
  từ ensemble lệch (shift 0,5–2,0, `P_bias` 0,013–0,605) giảm độ lệch
  chuẩn ước lượng `P` từ `0,00106` xuống `0,00026–0,00074` (tới 4 lần);
  nhưng shift 3,0 (`P_bias=0,982`, ESS trung vị 8/2.000) lại **tệ hơn
  trực tiếp** (`0,00126`). Đây là dạng thu nhỏ của cảnh báo sau con số
  "ba bậc độ lớn" của abstract: tăng tốc đến từ lệch *vừa*, không phải
  lệch tối đa.
- **Cảnh quan gồ ghề không chặn được lái.** 20 cảnh quan trọng số nền
  ngẫu nhiên (tỉ số tới 20:1): cả `d=6` lẫn `d=40` đều đạt ≥98% ở
  20/20 cảnh quan sau 150 bước, min `0,9998`. Ở quy mô này tính gồ ghề
  không tạo cực tiểu địa phương cho mục tiêu một giếng.
- **MFPT thiết kế được hai chiều và bất đối xứng.** Baseline 3,5; ngân
  sách `||θ||≤1` kéo MFPT xuống `2,16` (sàn tuyệt đối 2,0 = độ dài
  đường ngắn nhất) hoặc đẩy lên `17,6` (horizon 40; ngân sách 2 đẩy tới
  `37,6`, gần trần cắt horizon). Làm chậm dễ hơn làm nhanh nhiều bậc:
  nhanh bị chặn bởi hình học đồ thị, chậm chỉ bị chặn bởi horizon.
  Thêm phạt MFPT khi lái vào giếng đích đưa MFPT từ `2,54` về đúng sàn
  `2,00` mà `P3` vẫn `1,0000` — chỉ tốn chuẩn θ lớn hơn (9,8 → 19,7).
- **40 tham số, chỉ 2 bậc tự do rẽ nhánh.** Jacobian rẽ nhánh
  (3 giếng × 40 tham số) có trị riêng Gram `3,03; 1,54; 0` — hạng 2,
  không gian null 38 chiều. Nhiễu ngẫu nhiên `||θ||=1` chỉ dịch rẽ
  nhánh trung vị `0,18`, trong khi một bước đúng hướng gradient cùng
  chuẩn đưa `P3` từ `0,25` lên `0,94`. Phần lớn không gian tham số của
  cảnh quan 40 chiều trong abstract, nhìn qua observable rẽ nhánh, là
  gauge — gradient path-reweighting tự động đi trong 2 chiều còn lại.

## Chạy

```bash
python3 -m unittest discover -s tests   # 18 test, ~2 giây
python3 -m benchmarks.bench             # 8 bảng, ~28 giây
```

## English summary

Exact small-scale reconstruction of path-space inverse design via
differentiable path reweighting (arXiv:2612.35030, abstract only). A
Markov landscape with two intermediate states and three absorbing wells
has feature-parameterised edge weights `b_e·exp(A_e·θ)`, `d` up to 40;
branching probabilities, MFPT and score-function gradients are exact
Fractions via state DP, cross-checked against full path enumeration.
Findings: the score gradient is exact (matches finite differences to
5.5e-11) while per-trajectory derivatives are zero a.e.; steering above
98% into a target well needs enough parameters (d=2 stalls at 0.32
under unit norm budget, d=24/40 exceed 0.98); prescribed well splits
are hit to 1e-9 by plain gradient descent but momentum overshoots
90/5/5 into 100/0/0; one 4,000-trajectory ensemble reweights accurately
across shifts up to 2.0 with ESS decaying 3,467→639 as the expiry
clock; for a rare well (P=0.002) moderately biased ensembles cut
estimator sd up to 4x while over-biasing (ESS 8/2,000) is worse than
direct sampling; rugged random landscapes never block steering (20/20
at d=6 and d=40); MFPT is designable asymmetrically (3.5 → 2.16 fast,
→ 17.6 slow at unit budget, floor 2.0 set by graph geometry); and the
40-parameter branching Jacobian has rank 2 (nullity 38) — most of the
parameter space is gauge as seen by branching observables.

## Giấy phép

MIT.
