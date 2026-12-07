# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở chế độ mặc định (`decision`), chỉ đúng **37 / 1,194 token (3.1%)** thuộc quyết định cuối cùng của assistant (`<tool_call>…</tool_call><|im_end|>`) được tính loss, còn toàn bộ system prompt, định nghĩa 6 tool, câu hỏi người dùng, lịch sử hội thoại trước đó, `<tool_response>` và khối `<think>\n\n</think>\n\n` mở đầu đều bị gán `-100` để loại khỏi loss. Các khối `<tool_response>` tuyệt đối không được tính loss vì đó là kết quả trả về từ môi trường (SQLite của thế giới LogiX), không phải hành động của model; nếu tính loss lên tool result thì gradient sẽ ép model học cách tự bịa dữ liệu trả về (hallucinate observation) thay vì chờ môi trường cung cấp. Nếu dùng chế độ `everything` (tính loss cả 1,194 / 1,194 token), hơn 96% tín hiệu gradient sẽ bị pha loãng vào việc học thuộc system prompt, schema tool, đề bài và dữ liệu JSON trả về của database, làm giảm mạnh hiệu quả học quyết định gọi tool và gây overfitting vào ngữ cảnh cố định. Ngoài ra, kiểm tra `Render cả trajectory` chỉ cho `1/4` lượt có prefix khớp với lúc inference (vì chat template của Qwen3 chỉ chèn `<think>\n\n</think>\n\n` ở lượt assistant cuối), nên việc tách mỗi quyết định thành một dòng riêng lẻ là bắt buộc để đảm bảo `prompt lúc inference là prefix của text training = True` ở mọi bước.
