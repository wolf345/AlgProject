# footfallEng 接口说明（Android）

动态库：`libpeople_counting_api.so`，Java 类：`com.footfall.sdk.footfallEng`（需一并接入）。

---

## 接口

| 方法 | 说明 |
|------|------|
| `footfallEng()` | 构造实例（内部加载 native 对象）。 |
| `boolean init(String paramPath, String binPath)` | 加载 ncnn 模型（默认 **NanoDet** 后端）。 |
| `boolean init(String paramPath, String binPath, int backend)` | 加载 ncnn 模型并指定后端。`backend` 为 `BACKEND_YOLOFAST`(0) 或 `BACKEND_NANODET`(1)。 |
| `float[] analyze(Bitmap bitmap)` | 对一帧图片做人检测。成功返回数组；失败返回 `null`。 |
| `void release()` | 释放 native 资源，用完后调用。 |

### 后端与模型

| backend | 常量 | 模型文件 |
|---------|------|----------|
| NanoDet（默认） | `footfallEng.BACKEND_NANODET` | `nanodet-plus-260529.param` / `.bin`（单类 person） |
| YoloFast | `footfallEng.BACKEND_YOLOFAST` | `person_counting_fastest_coco.param` / `.bin` |

`backend` 与模型必须匹配，否则 `init` 可能失败或检测异常。

调用顺序：`构造` → `init`（成功）→ 多次 `analyze` → `release`。

---

## `analyze` 返回值

数组长度 `1 + N×5`，`N` 为人数：

- `result[0]`：人数 `N`
- 第 `i` 个人（`i` 从 0 到 `N-1`）：下标 `1 + i×5` 起连续 5 个数为  
  `xmin, ymin, xmax, ymax, score`（坐标相对传入的 Bitmap 像素）

---

## 调用示例（Kotlin）

```kotlin
val pc = footfallEng()
if (!pc.init(paramFile.absolutePath, binFile.absolutePath)) {
    return // 初始化失败
}
val result = pc.analyze(bitmap) ?: return // 检测失败
val n = result[0].toInt()
for (i in 0 until n) {
    val b = 1 + i * 5
    val xmin = result[b].toInt()
    val ymin = result[b + 1].toInt()
    val xmax = result[b + 2].toInt()
    val ymax = result[b + 3].toInt()
    val score = result[b + 4]
}
pc.release()
```

---

## 调用示例（Java，NanoDet 默认）

```java
footfallEng pc = new footfallEng();
try {
    // 默认 NanoDet，模型为 nanodet-plus-260529.param / .bin（单类 person）
    if (!pc.init(paramFile.getAbsolutePath(), binFile.getAbsolutePath())) {
        return; // 初始化失败
    }
    float[] result = pc.analyze(bitmap);
    if (result == null) {
        return; // 检测失败
    }
    int n = (int) result[0];
    for (int i = 0; i < n; i++) {
        int b = 1 + i * 5;
        int xmin = (int) result[b];
        int ymin = (int) result[b + 1];
        int xmax = (int) result[b + 2];
        int ymax = (int) result[b + 3];
        float score = result[b + 4];
    }
} finally {
    pc.release();
}
```

## 调用示例（Java，YoloFast）

```java
footfallEng pc = new footfallEng();
try {
    if (!pc.init(paramFile.getAbsolutePath(), binFile.getAbsolutePath(),
            footfallEng.BACKEND_YOLOFAST)) {
        return; // 初始化失败
    }
    float[] result = pc.analyze(bitmap);
    // 解析方式与 NanoDet 相同
} finally {
    pc.release();
}
```
