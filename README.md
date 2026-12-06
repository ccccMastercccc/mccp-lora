<div dir="rtl">

# mccp-lora: آداپتور LoRA دست‌ساز برای Qwen2.5-1.5B-Instruct

[English](README.md) | **فارسی**

یک آداپتور LoRA کوچک برای مدل [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
که از صفر و فقط با PyTorch و `transformers` پیاده‌سازی شده (بدون `peft`).
هدف آن اجرای مدل به‌عنوان **mccp**، یک دستیار شخصی فارسی‌زبان است.

> **توجه:** این آداپتور از نوع PEFT نیست و یک چک‌پوینت سفارشی (`mccp_lora.pt`) است.
> بنابراین با `PeftModel.from_pretrained(...)` بارگذاری نمی‌شود. به‌جای آن از `load_example.py` همین مخزن استفاده کنید.

## مشخصات آداپتور

| مورد | مقدار |
|---|---|
| مدل پایه | `Qwen/Qwen2.5-1.5B-Instruct` |
| روش | LoRA، پیاده‌سازی دستی (`LoRALinear`) |
| رتبه `r` | 8 |
| آلفا (alpha) | 16 (ضریب = alpha / r = 2) |
| ماژول‌های هدف | `q_proj`، `k_proj`، `v_proj`، `o_proj` در `self_attn` |
| لایه‌ها | هر ۲۸ لایه دیکودر |
| پارامترهای قابل آموزش | 2,179,072 (حدود ۰٫۱۴٪ مدل پایه) |
| نوع داده در چک‌پوینت | float32 |
| حجم فایل | حدود ۸٫۴ مگابایت |

## سیستم پرامپت

این آداپتور با سیستم پرامپت زیر استفاده می‌شود:

</div>

```
تو mccp هستی، دستیار شخصی masterc.
```

<div dir="rtl">

هنگام اجرا هم از همین سیستم پرامپت استفاده کنید. `load_example.py` به‌صورت پیش‌فرض آن را به کار می‌برد و با گزینه `--system` می‌توانید عوضش کنید.

## نمونه خروجی

رمزگشایی  (`do_sample=False`)، مدل پایه با float16 روی GTX 1650:

</div>

```
User:  ESP32 بهتره یا ESP8266؟
mccp:  بهتره با ESP32 استفاده کن. ESP32 امکانات بیشتری داره و معمولا برای شبکه و سرور مناسب‌تره. ...
```

<div dir="rtl">

## ساختار مخزن

</div>

```
.
├── README.md       # همین فایل (نسخه فارسی)
├── load_example.py    # بارگذاری مدل پایه، اعمال آداپتور و تولید متن
└── mccp_lora.pt       # وزن‌های آداپتور
```

<div dir="rtl">

## شروع سریع

</div>

```bash
pip install torch transformers
python load_example.py --prompt "ESP32 بهتره یا ESP8266؟"
```

<div dir="rtl">

گزینه‌ها:

</div>

```bash
python load_example.py --adapter mccp_lora.pt --max-new-tokens 512
python load_example.py --system "سیستم پرامپت دلخواه"
python load_example.py --no-lora    # فقط مدل پایه، برای مقایسه
```

<div dir="rtl">

به نسخه جدید `transformers` نیاز است (اسکریپت از آرگومان `dtype=` استفاده می‌کند).
داشتن GPU با CUDA اختیاری است؛ در غیر این صورت اسکریپت روی CPU و با float32 اجرا می‌شود.

## آداپتور چطور اعمال می‌شود

هر لایه `nn.Linear` هدف با یک پوشش `LoRALinear` جایگزین می‌شود و لایه اصلی ثابت (frozen) می‌ماند:

</div>

```
y = W x + b + (alpha / r) * B (A x)
```

<div dir="rtl">

ماتریس `A` شکل `[r, in_features]` و ماتریس `B` شکل `[out_features, r]` دارد.
بخش کم‌رتبه در float32 محاسبه و سپس به نوع داده فعال‌سازی برگردانده می‌شود، به همین دلیل مدل پایه می‌تواند float16 بماند.
بعد وزن‌های ذخیره‌شده با `model.load_state_dict(ckpt["state"], strict=False)` بارگذاری می‌شوند
(`strict=False` چون چک‌پوینت فقط `A` و `B` را دارد و وزن‌های مدل پایه در آن نیست).
کد کامل در `load_example.py` است.

## فرمت چک‌پوینت

`mccp_lora.pt` یک دیکشنری معمولی ذخیره‌شده با `torch.save` است:

</div>

```python
{
  "config": {"r": 8, "alpha": 16,
             "targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
             "base": "Qwen/Qwen2.5-1.5B-Instruct"},
  "state": {
    "model.layers.<i>.self_attn.<q|k|v|o>_proj.A": Tensor[r, in_features],
    "model.layers.<i>.self_attn.<q|k|v|o>_proj.B": Tensor[out_features, r],
    ...   # ۲۲۴ تنسور = ۲۸ لایه × ۴ پروجکشن × (A و B)
  },
}
```

<div dir="rtl">

## نکته امنیتی

چک‌پوینت فقط شامل تنسور و انواع ساده پایتون است و می‌شود آن را با
`torch.load(..., weights_only=True)` بارگذاری کرد؛ `load_example.py` هم همین کار را می‌کند.
فایل‌های `.pt` از منابع نامطمئن را بدون این گزینه بارگذاری نکنید.

## محدودیت‌ها

- یک مدل ۱٫۵ میلیارد پارامتری با یک آداپتور کوچک است: پاسخ‌ها ممکن است اشتباه یا ناسازگار باشند و غلط‌های دستوری و واژگانی فارسی داشته باشند.
- فقط با `Qwen2.5-1.5B-Instruct` کار می‌کند (ابعاد به اندازه hidden برابر ۱۵۳۶ و ۲۸ لایه وابسته است).

</div>
