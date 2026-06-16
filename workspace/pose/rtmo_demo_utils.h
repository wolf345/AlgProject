#ifndef RTMO_DEMO_UTILS_H
#define RTMO_DEMO_UTILS_H

#include <algorithm>
#include <cctype>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <iomanip>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

enum class RtmoInputKind
{
    ImageFile,
    ImageDir,
    NotFound,
};

inline bool rtmoHasImageExtension(const std::string &filename)
{
    const size_t dot = filename.find_last_of('.');
    if (dot == std::string::npos)
        return false;

    std::string ext = filename.substr(dot);
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp";
}

inline void rtmoCollectImagesRecursive(const std::string &dir, std::vector<std::string> &paths)
{
    DIR *dp = opendir(dir.c_str());
    if (!dp)
        return;

    while (const dirent *entry = readdir(dp))
    {
        if (std::strcmp(entry->d_name, ".") == 0 || std::strcmp(entry->d_name, "..") == 0)
            continue;

        const std::string full_path = dir + "/" + entry->d_name;
        struct stat st{};
        if (stat(full_path.c_str(), &st) != 0)
            continue;

        if (S_ISDIR(st.st_mode))
            rtmoCollectImagesRecursive(full_path, paths);
        else if (S_ISREG(st.st_mode) && rtmoHasImageExtension(entry->d_name))
            paths.push_back(full_path);
    }
    closedir(dp);
}

inline bool rtmoCollectImagePaths(const std::string &input, std::vector<std::string> &paths,
                                  RtmoInputKind &kind)
{
    paths.clear();
    struct stat st{};
    if (stat(input.c_str(), &st) != 0)
    {
        kind = RtmoInputKind::NotFound;
        return false;
    }

    if (S_ISDIR(st.st_mode))
    {
        kind = RtmoInputKind::ImageDir;
        rtmoCollectImagesRecursive(input, paths);
        std::sort(paths.begin(), paths.end());
        paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
        return !paths.empty();
    }

    if (S_ISREG(st.st_mode))
    {
        kind = RtmoInputKind::ImageFile;
        paths.push_back(input);
        return true;
    }

    kind = RtmoInputKind::NotFound;
    return false;
}

inline bool rtmoIsDirectory(const std::string &path)
{
    struct stat st{};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

inline bool rtmoTryParseFloat(const char *text, float &out)
{
    if (!text || !text[0])
        return false;
    char *end = nullptr;
    const double v = std::strtod(text, &end);
    if (end == text || (end && *end != '\0'))
        return false;
    out = static_cast<float>(v);
    return true;
}

inline std::string rtmoNormalizePath(const std::string &path)
{
    std::string out = path;
    while (!out.empty() && (out.back() == '/' || out.back() == '\\'))
        out.pop_back();
    return out;
}

inline std::string rtmoMakeRunTimestamp()
{
    std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
#if defined(_WIN32)
    localtime_s(&tm_buf, &now);
#else
    localtime_r(&now, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y%m%d_%H%M%S");
    return oss.str();
}

inline void rtmoEnsureDirectory(const std::string &dir)
{
    mkdir(dir.c_str(), 0755);
}

inline void rtmoEnsureParentDirs(const std::string &file_path)
{
    for (size_t i = 1; i < file_path.size(); ++i)
    {
        if (file_path[i] != '/')
            continue;
        const std::string sub = file_path.substr(0, i);
        if (!sub.empty())
            mkdir(sub.c_str(), 0755);
    }
}

inline std::string rtmoReplaceExtension(const std::string &path, const std::string &new_ext)
{
    const size_t slash = path.find_last_of("/\\");
    const size_t dot = path.find_last_of('.');
    if (dot == std::string::npos || (slash != std::string::npos && dot < slash))
        return path + new_ext;
    return path.substr(0, dot) + new_ext;
}

inline std::string rtmoRelativeImagePath(const std::string &input_root, const std::string &image_path)
{
    const std::string root = rtmoNormalizePath(input_root);
    if (image_path.size() > root.size() && image_path.compare(0, root.size(), root) == 0 &&
        image_path[root.size()] == '/')
        return image_path.substr(root.size() + 1);
    const size_t slash = image_path.find_last_of("/\\");
    return (slash == std::string::npos) ? image_path : image_path.substr(slash + 1);
}

inline std::string rtmoMakeBatchOutputPath(const std::string &run_dir, const std::string &input_root,
                                           RtmoInputKind input_kind, const std::string &image_path,
                                           const char *suffix)
{
    const std::string rel = (input_kind == RtmoInputKind::ImageDir)
                                ? rtmoRelativeImagePath(input_root, image_path)
                                : rtmoRelativeImagePath("", image_path);
    return run_dir + "/" + rtmoReplaceExtension(rel, suffix);
}

inline std::string rtmoDefaultSingleOutput(const std::string &input_path, const char *suffix)
{
    return rtmoReplaceExtension(input_path, suffix);
}

#endif // RTMO_DEMO_UTILS_H
