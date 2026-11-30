# 資料

**影像不能轉傳、不能放上 GitHub、不能放進公開的簡報。** 公開時只放程式、統計結果和圖表（不含原始照片）。

| 資料夾 | 內容 | 來源 | 授權 |
|---|---|---|---|
| `ExDark_raw/ExDark/` | 7,363 張低光照片，依類別分 12 個資料夾 | [ExDark 官方](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset)（Google Drive，1.5 GB） | 非商業學術研究、教育可用；影像本身另有第三方權利；**不能轉傳或重新打包**。和公司合作或受公司贊助時，要先取得作者書面同意。條款全文：`ExDark_raw/DATASET_TERMS.md` |
| `ExDark_raw/ExDark_Annno/` | 每張影像一個 `.txt`，格式 `類別 左 上 寬 高 …` | 同上（4.2 MB） | 同上 |
| `ExDark_raw/imageclasslist.txt` | 每張影像的類別、光線類型、室內外、分組 | 官方 GitHub | 同上 |
| `COCO_raw/val2017/`、`annotations/instances_val2017.json` | COCO 2017 驗證集 5,000 張與標註 | [cocodataset.org](https://cocodataset.org) | 標註 CC BY 4.0；影像依各自的 Flickr 授權 |

## 處理

- 讀圖**不套用 EXIF 旋轉**（標註是在原始像素上做的）；EXIF 有旋轉標記的 8 張剔除。
- 沒有任何標註的 1 張剔除。
- 16 個超出影像邊界的框裁到邊界內。
- 灰階、調色盤、含透明的影像（共 100 張）轉成 RGB。
- COCO 只用含 12 類的影像（3,582 張），相對面積 < 0.002 的物體不當標準答案。

## 重新下載

```
ExDark 影像：https://drive.google.com/file/d/1BHmPgu8EsHoFDDkMGLVoXIlCth2dW6Yx
ExDark 標註：https://drive.google.com/file/d/1P3iO3UYn7KoBi5jiUkogJq96N6maZS1i
COCO：http://images.cocodataset.org/zips/val2017.zip
      http://images.cocodataset.org/annotations/annotations_trainval2017.zip
```

解壓到上表的位置即可。
