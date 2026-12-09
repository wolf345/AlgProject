# footfallEng 接口说明（Android）

动态库：`libpeople_counting_api.so`，Java 类：`com.footfall.sdk.footfallEng`。

输入均为 **BGR 连续字节数组**（`width * height * 3`），无 Bitmap 接口。

---

## 接口

| 方法 | 说明 |
|------|------|
| `footfallEng()` | 构造实例。 |
| `boolean init(String paramPath, String binPath)` | 加载 ncnn 模型（默认 **NanoDet**）。 |
| `boolean init(String paramPath, String binPath, int backend)` | 指定 `BACKEND_YOLOFAST`(0) 或 `BACKEND_NANODET`(1)。 |
| `float[] analyze(int width, int height, byte[] bgrBuffer)` | 人体检测。 |
| `float similarity(int cw, int ch, byte[] curr, int pw, int ph, byte[] prev)` | 两帧融合相似度 [0,1]，门控由上层判定。 |
| `void release()` | 释放 native 资源。 |

### 模型

| backend | 模型文件 |
|---------|----------|
| NanoDet（默认） | `nanodet-plus-260529.param` / `.bin` |
| YoloFast | `person_counting_fastest_coco.param` / `.bin` |

### 门控常量

`DEFAULT_SCENE_THRESHOLD = 0.7f`：`similarity >= 0.7` 视为场景无变化，可跳过检测。

---

## 返回值

**analyze：** `[N, xmin, ymin, xmax, ymax, score, ...]`

**similarity：** `[0, 1]` 融合相似度；首帧 `prev=null` 且 `pw/ph=0` 返回 `0`；参数无效返回 `-1`。

---

## Kotlin 示例

```kotlin
val eng = footfallEng()
eng.init(paramPath, binPath)

var prevBgr: ByteArray? = null
val sim = eng.similarity(w, h, currBgr, 0, 0, prevBgr)
if (sim >= 0f && sim < footfallEng.DEFAULT_SCENE_THRESHOLD) {
    val det = eng.analyze(w, h, currBgr)
}
prevBgr = currBgr

eng.release()
```
