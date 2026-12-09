#include "rtmo_postprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <opencv2/imgproc/imgproc.hpp>
#include <cstdio>

namespace {

inline float silu(float x)
{
    return x / (1.f + std::exp(-x));
}

inline float relu(float x)
{
    return x > 0.f ? x : 0.f;
}

void linear(const float *in, int in_dim, float *out, int out_dim,
            const std::vector<float> &w, const float *bias)
{
    for (int o = 0; o < out_dim; o++)
    {
        float sum = bias ? bias[o] : 0.f;
        const float *row = w.data() + o * in_dim;
        for (int i = 0; i < in_dim; i++)
            sum += row[i] * in[i];
        out[o] = sum;
    }
}

float box_iou(const float a[4], const float b[4])
{
    float xx1 = std::max(a[0], b[0]);
    float yy1 = std::max(a[1], b[1]);
    float xx2 = std::min(a[2], b[2]);
    float yy2 = std::min(a[3], b[3]);
    float inter = std::max(0.f, xx2 - xx1) * std::max(0.f, yy2 - yy1);
    float area_a = (a[2] - a[0]) * (a[3] - a[1]);
    float area_b = (b[2] - b[0]) * (b[3] - b[1]);
    return inter / (area_a + area_b - inter + 1e-6f);
}

void nms_candidates(std::vector<RtmoCandidate> &cands, float thr, int max_num)
{
    std::sort(cands.begin(), cands.end(), [](const RtmoCandidate &a, const RtmoCandidate &b) {
        return a.score > b.score;
    });
    std::vector<RtmoCandidate> picked;
    for (const auto &c : cands)
    {
        int keep = 1;
        for (const auto &p : picked)
        {
            if (box_iou(c.box, p.box) > thr)
            {
                keep = 0;
                break;
            }
        }
        if (keep)
            picked.push_back(c);
        if ((int)picked.size() >= max_num)
            break;
    }
    cands.swap(picked);
}

void softmax_weighted_sum(const float *logits, int n, const float *values, float &out_sum, float &out_norm)
{
    float maxv = logits[0];
    for (int i = 1; i < n; i++)
        maxv = std::max(maxv, logits[i]);
    out_sum = 0.f;
    out_norm = 0.f;
    for (int i = 0; i < n; i++)
    {
        float e = std::exp(std::max(-50000.f, std::min(50000.f, logits[i] - maxv)));
        out_norm += e;
        out_sum += e * values[i];
    }
}

void decode_keypoints(const float box[4], const float pose_vec[RTMO_POSE_DIM],
                      const float grid[2], const RtmoDccWeights &w,
                      float kpts_xy[RTMO_NUM_JOINTS][2])
{
    const int gau = 128;
    const int bx = 192;
    const int by = 256;
    const int bd = 64;

    float v320[2176];
    linear(pose_vec, RTMO_POSE_DIM, v320, 2176, w.linear8_w, w.linear8_b.data());

    float v321[RTMO_NUM_JOINTS * gau];
    std::memcpy(v321, v320, sizeof(v321));

    float v325[RTMO_NUM_JOINTS * gau];
    for (int j = 0; j < RTMO_NUM_JOINTS; j++)
    {
        float norm = 0.f;
        for (int d = 0; d < gau; d++)
        {
            float v = v321[j * gau + d];
            norm += v * v;
        }
        norm = std::sqrt(norm) * 0.088388f;
        if (norm < 1e-5f)
            norm = 1e-5f;
        for (int d = 0; d < gau; d++)
            v325[j * gau + d] = (v321[j * gau + d] / norm) * 1.781901f;
    }

    float v326[RTMO_NUM_JOINTS * 640];
    for (int j = 0; j < RTMO_NUM_JOINTS; j++)
        linear(v325 + j * gau, gau, v326 + j * 640, 640, w.linear0_w, nullptr);

    float v327[RTMO_NUM_JOINTS * 640];
    for (int i = 0; i < RTMO_NUM_JOINTS * 640; i++)
        v327[i] = silu(v326[i]);

    float v328[RTMO_NUM_JOINTS * 256];
    float v329[RTMO_NUM_JOINTS * 256];
    float v330[RTMO_NUM_JOINTS * gau];
    for (int j = 0; j < RTMO_NUM_JOINTS; j++)
    {
        std::memcpy(v328 + j * 256, v327 + j * 640, 256 * sizeof(float));
        std::memcpy(v329 + j * 256, v327 + j * 640 + 256, 256 * sizeof(float));
        std::memcpy(v330 + j * gau, v327 + j * 640 + 512, gau * sizeof(float));
    }

    float v333[RTMO_NUM_JOINTS * gau];
    float v336[RTMO_NUM_JOINTS * gau];
    for (int j = 0; j < RTMO_NUM_JOINTS; j++)
    {
        for (int d = 0; d < gau; d++)
        {
            v333[j * gau + d] = v330[j * gau + d] * w.mul1503[d] + w.add1505[j * gau + d];
            v336[j * gau + d] = v330[j * gau + d] * w.mul1507[d] + w.add1509[j * gau + d];
        }
    }

    float v338[RTMO_NUM_JOINTS * RTMO_NUM_JOINTS];
    for (int i = 0; i < RTMO_NUM_JOINTS; i++)
    {
        for (int j = 0; j < RTMO_NUM_JOINTS; j++)
        {
            float sum = 0.f;
            for (int d = 0; d < gau; d++)
                sum += v333[i * gau + d] * v336[j * gau + d];
            v338[i * RTMO_NUM_JOINTS + j] = sum;
        }
    }

    float v340[RTMO_NUM_JOINTS * RTMO_NUM_JOINTS];
    for (int i = 0; i < RTMO_NUM_JOINTS * RTMO_NUM_JOINTS; i++)
        v340[i] = relu(v338[i] / 11.31371f);

    float v341[RTMO_NUM_JOINTS * RTMO_NUM_JOINTS];
    for (int i = 0; i < RTMO_NUM_JOINTS * RTMO_NUM_JOINTS; i++)
        v341[i] = v340[i] * v340[i];

    float v342[RTMO_NUM_JOINTS * 256];
    for (int i = 0; i < RTMO_NUM_JOINTS; i++)
    {
        for (int o = 0; o < 256; o++)
        {
            float sum = 0.f;
            for (int k = 0; k < RTMO_NUM_JOINTS; k++)
                sum += v341[i * RTMO_NUM_JOINTS + k] * v329[k * 256 + o];
            v342[i * 256 + o] = sum;
        }
    }

    float v343[RTMO_NUM_JOINTS * 256];
    for (int j = 0; j < RTMO_NUM_JOINTS; j++)
    {
        for (int d = 0; d < 256; d++)
            v343[j * 256 + d] = v328[j * 256 + d] * v342[j * 256 + d];
    }

    float v344[RTMO_NUM_JOINTS * gau];
    for (int j = 0; j < RTMO_NUM_JOINTS; j++)
        linear(v343 + j * 256, 256, v344 + j * gau, gau, w.linear1_w, nullptr);

    float v346[RTMO_NUM_JOINTS * gau];
    for (int j = 0; j < RTMO_NUM_JOINTS; j++)
    {
        for (int d = 0; d < gau; d++)
            v346[j * gau + d] = v321[j * gau + d] * w.gau_scale[d] + v344[j * gau + d];
    }

    float x1 = box[0], y1 = box[1], x2 = box[2], y2 = box[3];
    float wh_w = (x2 - x1) * 1.25f;
    float wh_h = (y2 - y1) * 1.25f;
    float ctr_x = (x2 + x1) * 0.5f;
    float ctr_y = (y2 + y1) * 0.5f;
    float gx = grid[0], gy = grid[1];

    float delta_y = ctr_y - gy;
    float delta_x = ctr_x - gx;

    float v355[bx];
    float v357[by];
    for (int i = 0; i < bx; i++)
        v355[i] = w.mul1531[i] * wh_w + delta_x;
    for (int i = 0; i < by; i++)
        v357[i] = w.mul1544[i] * wh_h + delta_y;

    float v366[bx * gau];
    float v369[by * gau];
    for (int i = 0; i < bx; i++)
    {
        for (int b = 0; b < bd; b++)
        {
            float ang = v355[i] / w.div1553[b];
            v366[i * gau + b] = std::cos(ang);
            v366[i * gau + bd + b] = std::sin(ang);
        }
        float row_in[gau];
        float row_out[gau];
        std::memcpy(row_in, v366 + i * gau, gau * sizeof(float));
        linear(row_in, gau, row_out, gau, w.linear9_w, w.linear9_b.data());
        std::memcpy(v366 + i * gau, row_out, gau * sizeof(float));
    }
    for (int i = 0; i < by; i++)
    {
        for (int b = 0; b < bd; b++)
        {
            float ang = v357[i] / w.div1553_s[b];
            v369[i * gau + b] = std::cos(ang);
            v369[i * gau + bd + b] = std::sin(ang);
        }
        float row_in[gau];
        float row_out[gau];
        std::memcpy(row_in, v369 + i * gau, gau * sizeof(float));
        linear(row_in, gau, row_out, gau, w.linear10_w, w.linear10_b.data());
        std::memcpy(v369 + i * gau, row_out, gau * sizeof(float));
    }

    float v374[RTMO_NUM_JOINTS * bx];
    float v375[RTMO_NUM_JOINTS * by];
    for (int j = 0; j < RTMO_NUM_JOINTS; j++)
    {
        for (int i = 0; i < bx; i++)
        {
            float sum = 0.f;
            for (int d = 0; d < gau; d++)
                sum += v346[j * gau + d] * v366[i * gau + d];
            v374[j * bx + i] = sum;
        }
        for (int i = 0; i < by; i++)
        {
            float sum = 0.f;
            for (int d = 0; d < gau; d++)
                sum += v346[j * gau + d] * v369[i * gau + d];
            v375[j * by + i] = sum;
        }
    }

    for (int j = 0; j < RTMO_NUM_JOINTS; j++)
    {
        float sum_x, norm_x, sum_y, norm_y;
        softmax_weighted_sum(v374 + j * bx, bx, v355, sum_x, norm_x);
        softmax_weighted_sum(v375 + j * by, by, v357, sum_y, norm_y);
        kpts_xy[j][0] = sum_x / (norm_x + 1e-6f) + gx;
        kpts_xy[j][1] = sum_y / (norm_y + 1e-6f) + gy;
    }
}

} // namespace

bool rtmo_dcc_load(const char *path, RtmoDccWeights &w)
{
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return false;

    char magic[4];
    if (fread(magic, 1, 4, fp) != 4 || std::memcmp(magic, "RTMO", 4) != 0)
    {
        fclose(fp);
        return false;
    }

    uint32_t version = 0, count = 0;
    fread(&version, 4, 1, fp);
    fread(&count, 4, 1, fp);
    if (version != 1 || count != 21)
    {
        fclose(fp);
        return false;
    }

    std::vector<std::vector<float>> blobs;
    for (uint32_t i = 0; i < count; i++)
    {
        uint32_t n = 0;
        fread(&n, 4, 1, fp);
        std::vector<float> buf(n);
        fread(buf.data(), sizeof(float), n, fp);
        blobs.push_back(std::move(buf));
    }
    fclose(fp);

    w.linear8_w = blobs[0];
    w.linear8_b = blobs[1];
    w.linear0_w = blobs[2];
    w.linear1_w = blobs[3];
    w.linear9_w = blobs[4];
    w.linear9_b = blobs[5];
    w.linear10_w = blobs[6];
    w.linear10_b = blobs[7];
    w.mul1503 = blobs[8];
    w.add1505 = blobs[9];
    w.mul1507 = blobs[10];
    w.add1509 = blobs[11];
    w.gau_scale = blobs[12];
    w.mul1531 = blobs[13];
    w.mul1544 = blobs[14];
    w.div1553 = blobs[15];
    w.div1553_s = blobs[16];
    w.grids = blobs[17];
    w.bbox_mul = blobs[18];
    w.bbox_add = blobs[19];
    w.bbox_mul_exp = blobs[20];
    return true;
}

static void decode_bbox_xyxy(int index, const float raw[4], const RtmoDccWeights &w, float box[4])
{
    const float mul = w.bbox_mul[index];
    const float add0 = w.bbox_add[index * 2 + 0];
    const float add1 = w.bbox_add[index * 2 + 1];
    const float mul_exp = w.bbox_mul_exp[index];

    const float v244 = raw[0] * mul + add0;
    const float v245 = raw[1] * mul + add1;
    const float v246 = std::exp(raw[2]) * mul_exp;
    const float v247 = std::exp(raw[3]) * mul_exp;

    const float v248 = v246 * 0.5f;
    const float v250 = v247 * 0.5f;
    box[0] = v244 - v248;
    box[1] = v245 - v250;
    box[2] = v244 + v248;
    box[3] = v245 + v250;
}

void rtmo_postprocess(const std::vector<RtmoCandidate> &candidates,
                      const RtmoDccWeights &weights,
                      float nms_threshold,
                      int max_per_img,
                      std::vector<RtmoDecoded> &out)
{
    out.clear();
    std::vector<RtmoCandidate> cands = candidates;
    nms_candidates(cands, nms_threshold, max_per_img);

    for (const auto &c : cands)
    {
        RtmoDecoded dec;
        dec.score = c.score;
        // backbone 输出已是 letterbox 坐标系 xyxy（与 rtmo_postprocess.py 一致）
        dec.rect = cv::Rect_<float>(c.box[0], c.box[1], c.box[2] - c.box[0], c.box[3] - c.box[1]);
        const float *grid = weights.grids.data() + c.index * 2;
        float kxy[RTMO_NUM_JOINTS][2];
        decode_keypoints(c.box, c.pose_vec, grid, weights, kxy);
        for (int j = 0; j < RTMO_NUM_JOINTS; j++)
            dec.keypoints[j] = cv::Point3f(kxy[j][0], kxy[j][1], c.kpt_vis[j]);
        out.push_back(dec);
    }
}

namespace {

static const int kCocoSkeleton[][2] = {
    {0, 1}, {0, 2}, {1, 3}, {2, 4}, {5, 6}, {5, 7}, {7, 9}, {6, 8}, {8, 10},
    {5, 11}, {6, 12}, {11, 12}, {11, 13}, {13, 15}, {12, 14}, {14, 16}};

constexpr float kKptVisDrawMin = 0.05f;  // 低于此值视为无效，不画
constexpr float kKptVisDrawHigh = 0.3f;  // 高于此为高置信（亮黄点/粗骨架）

static cv::Scalar bone_color(float vis)
{
    if (vis >= kKptVisDrawHigh)
        return cv::Scalar(255, 0, 255);
    return cv::Scalar(200, 120, 255); // 遮挡/低置信：浅洋红
}

static cv::Scalar joint_color(float vis)
{
    if (vis >= kKptVisDrawHigh)
        return cv::Scalar(0, 255, 255);
    return cv::Scalar(0, 165, 255); // 遮挡/低置信：橙色
}

} // namespace

int rtmo_draw(cv::Mat &bgr, const std::vector<RtmoObject> &objects)
{
    if (bgr.empty())
        return -1;

    for (const auto &obj : objects)
    {
        const int x1 = (int)obj.rect.x;
        const int y1 = (int)obj.rect.y;
        const int x2 = (int)(obj.rect.x + obj.rect.width);
        const int y2 = (int)(obj.rect.y + obj.rect.height);
        cv::rectangle(bgr, cv::Point(x1, y1), cv::Point(x2, y2), cv::Scalar(0, 255, 0), 3);

        char label[32];
        std::snprintf(label, sizeof(label), "person %.2f", obj.score);
        int baseline = 0;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
        const int ty = std::max(ts.height + 4, y1 - 4);
        cv::rectangle(bgr, cv::Point(x1, ty - ts.height - 4),
                      cv::Point(x1 + ts.width + 4, ty + baseline), cv::Scalar(0, 255, 0), cv::FILLED);
        cv::putText(bgr, label, cv::Point(x1 + 2, ty), cv::FONT_HERSHEY_SIMPLEX, 0.7,
                    cv::Scalar(0, 0, 0), 2);

        for (const auto &sk : kCocoSkeleton)
        {
            const cv::Point3f &pa = obj.keypoints[sk[0]];
            const cv::Point3f &pb = obj.keypoints[sk[1]];
            if (pa.z < kKptVisDrawMin || pb.z < kKptVisDrawMin)
                continue;
            const float link_vis = std::min(pa.z, pb.z);
            const int thickness = link_vis >= kKptVisDrawHigh ? 3 : 2;
            cv::line(bgr, cv::Point((int)pa.x, (int)pa.y), cv::Point((int)pb.x, (int)pb.y),
                     bone_color(link_vis), thickness, cv::LINE_AA);
        }

        for (int j = 0; j < RTMO_NUM_JOINTS; j++)
        {
            const float vis = obj.keypoints[j].z;
            if (vis < kKptVisDrawMin)
                continue;
            const int radius = vis >= kKptVisDrawHigh ? 5 : 4;
            cv::circle(bgr, cv::Point((int)obj.keypoints[j].x, (int)obj.keypoints[j].y), radius,
                       joint_color(vis), -1, cv::LINE_AA);
            cv::circle(bgr, cv::Point((int)obj.keypoints[j].x, (int)obj.keypoints[j].y), radius,
                       cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
        }
    }
    return 0;
}
