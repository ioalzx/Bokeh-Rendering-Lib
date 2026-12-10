#include "bokeh_utils.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/stitching/detail/blenders.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

struct Layer {
    double lower;
    double upper;
    int diameter;
};

struct FilteredLayer {
    cv::Mat image;
    cv::Mat mask;
};

double mean_extent(cv::Size size) {
    return 0.5 * size.width + 0.5 * size.height;
}

void validate(const cv::Mat& source, const cv::Mat& depth, const cv::Mat& kernel,
              const BokehOptions& options) {
    if (source.empty() || depth.empty() || source.size() != depth.size() ||
        source.dims != 2 || depth.dims != 2) {
        throw std::invalid_argument("Source and depth must be nonempty BGR and grayscale images of equal size");
    }
    if (kernel.empty() || kernel.dims != 2 || kernel.type() != CV_8UC1 ||
        cv::countNonZero(kernel) == 0) {
        throw std::invalid_argument("Kernel must be a nonempty grayscale image with positive weights");
    }
    if (!std::isfinite(options.focus) || options.focus < 0 || options.focus > 1 ||
        !std::isfinite(options.blurStrength) || options.blurStrength < 0 ||
        !std::isfinite(options.aperture) || options.aperture < 0 ||
        !std::isfinite(options.highlightPower) || options.highlightPower <= 0 ||
        options.highlightPower > 8 || options.levels < 1 || options.levels > 256) {
        throw std::invalid_argument("Rendering options are outside their supported range");
    }
}

std::vector<Layer> make_layers(cv::Size size, const BokehOptions& options) {
    const double dof = compute_dof(options.focus, options.aperture);
    const double maxDiameter = mean_extent(size);
    std::vector<Layer> layers;
    layers.reserve(options.levels);
    for (int i = 0; i < options.levels; ++i) {
        const double lower = static_cast<double>(i) / options.levels;
        const double upper = static_cast<double>(i + 1) / options.levels;
        const double coc = compute_coc((lower + upper) / 2, options.focus, dof,
                                       options.blurStrength);
        const int diameter = static_cast<int>(coc * maxDiameter) | 1;
        if (!layers.empty() && layers.back().diameter == diameter) {
            layers.back().upper = upper;
        } else {
            layers.push_back({lower, upper, diameter});
        }
    }
    return layers;
}

cv::Mat normalized_kernel(const cv::Mat& kernel, int diameter, int interpolation) {
    cv::Mat weights;
    cv::resize(kernel, weights, cv::Size(diameter, diameter), 0, 0, interpolation);
    double total = cv::sum(weights)[0];
    if (total == 0) {
        // A sparse aperture can vanish when point-sampled at small diameters.
        cv::resize(kernel, weights, cv::Size(diameter, diameter), 0, 0, cv::INTER_AREA);
        total = cv::sum(weights)[0];
        if (total == 0) {
            return cv::Mat::ones(1, 1, CV_32F);
        }
    }
    weights.convertTo(weights, CV_32F, 1.0 / total);
    return weights;
}

cv::Mat depth_mask(const cv::Mat& depth, const Layer& layer) {
    cv::Mat mask;
    if (depth.depth() == CV_64F) {
        const double upper = layer.upper == 1 ? 1 : std::nextafter(layer.upper, 0.0);
        cv::inRange(depth, layer.lower, upper, mask);
        return mask;
    }

    // Translate the half-open normalized depth interval to inclusive byte bounds.
    int low = 255;
    int high = 0;
    for (int value = 0; value < 256; ++value) {
        const double normalized = (255 - value) / 255.0;
        if (normalized >= layer.lower &&
            (normalized < layer.upper || layer.upper == 1)) {
            low = std::min(low, value);
            high = std::max(high, value);
        }
    }

    if (low <= high) {
        cv::inRange(depth, low, high, mask);
    }
    return mask;
}

FilteredLayer filter_layer(const Layer& layer, const cv::Mat& source,
                           const cv::Mat& powered, const cv::Mat& depth,
                           const cv::Mat& kernel, const BokehOptions& options) {
    FilteredLayer result;
    result.mask = depth_mask(depth, layer);
    if (result.mask.empty() || cv::countNonZero(result.mask) == 0) {
        return {};
    }
    const int outputType = options.multiband ? CV_16S : CV_8U;
    if (layer.diameter == 1) {
        source.convertTo(result.image, outputType);
        return result;
    }

    const cv::Mat weights = normalized_kernel(kernel, layer.diameter, cv::INTER_LINEAR);
    cv::Mat filtered;
    cv::filter2D(powered, filtered, -1, weights);
    cv::max(filtered, 0, filtered);
    cv::pow(filtered, 1 / options.highlightPower, filtered);
    filtered.convertTo(result.image, outputType, 255);

    cv::Mat coverage;
    result.mask.convertTo(coverage, CV_32F);
    cv::filter2D(coverage, coverage, -1, weights);
    cv::compare(coverage, 0.0001, result.mask, cv::CMP_GE);
    return result;
}

cv::Mat render_layers(const cv::Mat& source, const cv::Mat& depth, const cv::Mat& kernel,
                      const BokehOptions& options) {
    validate(source, depth, kernel, options);
    const auto layers = make_layers(source.size(), options);
    if (layers.size() == 1 && layers.front().diameter == 1) {
        cv::Mat sharp;
        source.convertTo(sharp, CV_8U);
        return sharp;
    }

    cv::Mat powered;
    source.convertTo(powered, CV_32F, 1.0 / 255);
    cv::pow(powered, options.highlightPower, powered);
    cv::Mat flipped;
    cv::flip(kernel, flipped, -1);

    cv::detail::MultiBandBlender blender(false, 2);
    cv::Mat finalImage;
    if (options.multiband) {
        blender.prepare(cv::Rect({}, source.size()));
    } else {
        finalImage = cv::Mat::zeros(source.size(), CV_8UC3);
    }
    cv::Mat covered = cv::Mat::zeros(source.size(), CV_8U);
    cv::Mat visible;

    // Keep only one batch of filtered layers alive while compositing in depth order.
    constexpr int batchSize = 4;
    const int count = static_cast<int>(layers.size());
    for (int start = 0; start < count; start += batchSize) {
        const int size = std::min(batchSize, count - start);
        std::array<FilteredLayer, batchSize> batch;
        cv::parallel_for_(cv::Range(0, size), [&](const cv::Range& range) {
            for (int i = range.start; i < range.end; ++i) {
                batch[i] = filter_layer(layers[start + i], source, powered, depth,
                                        flipped, options);
            }
        });
        for (int i = 0; i < size; ++i) {
            const auto& layer = batch[i];
            if (layer.image.empty()) {
                continue;
            }
            cv::bitwise_not(covered, visible);
            cv::bitwise_and(visible, layer.mask, visible);
            if (options.multiband) {
                blender.feed(layer.image, visible, {});
            } else {
                layer.image.copyTo(finalImage, visible);
            }
            cv::bitwise_or(covered, layer.mask, covered);
        }
    }

    if (options.multiband) {
        cv::Mat mask;
        blender.blend(finalImage, mask);
        finalImage.convertTo(finalImage, CV_8U);
    }
    // Apertures with a hole in the center can leave isolated pixels uncovered.
    cv::bitwise_not(covered, visible);
    if (cv::countNonZero(visible) != 0) {
        cv::Mat sharp;
        source.convertTo(sharp, CV_8U);
        sharp.copyTo(finalImage, visible);
    }
    return finalImage;
}

} // namespace

cv::Mat render_bokeh(const cv::Mat& source, const cv::Mat& depth, const cv::Mat& kernel,
                     const BokehOptions& options) {
    if (source.type() != CV_8UC3 || depth.type() != CV_8UC1) {
        throw std::invalid_argument("Source and depth must be 8-bit BGR and grayscale images");
    }
    return render_layers(source, depth, kernel, options);
}

cv::Mat create_circular_mask(int size, double radius) {
    if (size <= 0 || !std::isfinite(radius) || radius < 0) {
        throw std::invalid_argument("Invalid circular mask size or radius");
    }
    cv::Mat mask(size, size, CV_8U);
    const int center = size / 2;
    const double effectiveRadius = radius == 0 ? center : std::floor(radius);
    for (int y = 0; y < size; ++y) {
        auto* row = mask.ptr<uchar>(y);
        for (int x = 0; x < size; ++x) {
            const double dx = x - center;
            const double dy = y - center;
            row[x] = dx * dx + dy * dy <= effectiveRadius * effectiveRadius ? 255 : 0;
        }
    }
    return mask;
}

double compute_dof(double f_depth, double weight) {
    return std::min(1.0, weight * (f_depth * f_depth));
}

double compute_coc(double o_depth, double f_depth, double dof, double weight) {
    const double distance = std::max(0.0, std::abs(o_depth - f_depth) - dof / 2);
    return std::min(1.0, weight * distance);
}

uchar* bokeh_rendering_approx_h(int rows, int cols, uchar* img_src_p, uchar* depth_map_src_p,
                                double f_depth, double weight_coc, double weight_dof,
                                const char* kernel_path, int level, double bokeh_level,
                                bool lap_b) {
    if (rows <= 0 || cols <= 0 || !img_src_p || !depth_map_src_p || !kernel_path ||
        std::numeric_limits<std::size_t>::max() / sizeof(cv::Vec3d) /
            static_cast<std::size_t>(rows) < static_cast<std::size_t>(cols)) {
        return nullptr;
    }
    try {
        const cv::Mat source(rows, cols, CV_64FC3, img_src_p);
        const cv::Mat rawDepth(rows, cols, CV_64F, depth_map_src_p);
        if (!cv::checkRange(source, true, nullptr, 0, 256) ||
            !cv::checkRange(rawDepth, true, nullptr, 0, 256)) {
            return nullptr;
        }
        const cv::Mat depth = 1 - rawDepth / 255.0;
        const auto kernel = cv::imread(kernel_path, cv::IMREAD_GRAYSCALE);
        const auto result = render_layers(source, depth, kernel,
            {f_depth, weight_coc, weight_dof, level, bokeh_level, lap_b});
        const auto bytesPerRow = static_cast<std::size_t>(cols) * result.elemSize();
        auto* buffer = static_cast<uchar*>(std::malloc(bytesPerRow * rows));
        if (buffer) {
            for (int y = 0; y < rows; ++y) {
                std::memcpy(buffer + y * bytesPerRow, result.ptr(y), bytesPerRow);
            }
        }
        return buffer;
    } catch (...) {
        return nullptr;
    }
}

void release(uchar* data) {
    std::free(data);
}

cv::Mat bokeh_rendering(std::string input_path, std::string depth_map_path,
                        double f_depth, double weight_coc, double weight_dof,
                        const std::string& kernel_path) {
    const auto source = cv::imread(input_path, cv::IMREAD_COLOR);
    const auto depth = cv::imread(depth_map_path, cv::IMREAD_GRAYSCALE);
    const auto kernel = cv::imread(kernel_path, cv::IMREAD_GRAYSCALE);
    validate(source, depth, kernel, {f_depth, weight_coc, weight_dof});
    cv::Mat powered;
    source.convertTo(powered, CV_64F);
    cv::pow(powered, 3, powered);
    cv::Mat total = powered.clone();
    cv::Mat weights(depth.size(), CV_64F, cv::Scalar(1));
    cv::Scalar mean, deviation;
    cv::meanStdDev(depth, mean, deviation);
    const double dof = compute_dof(f_depth, weight_dof);
    std::array<cv::Mat, 256> kernels;
    for (int y = 0; y < source.rows; ++y) {
        const auto* depths = depth.ptr<uchar>(y);
        for (int x = 0; x < source.cols; ++x) {
            const int value = depths[x];
            const double coc = compute_coc((255 - value) / 255.0, f_depth, dof, weight_coc);
            const int diameter = static_cast<int>(coc * mean_extent(source.size()));
            if (diameter == 0) {
                continue;
            }
            const int radius = diameter / 2 + diameter % 2;
            auto& resized = kernels[value];
            if (resized.empty()) {
                cv::resize(kernel, resized, cv::Size(2 * radius + 1, 2 * radius + 1),
                           0, 0, cv::INTER_NEAREST);
            }
            const auto color = powered.at<cv::Vec3d>(y, x);
            const int top = y - radius;
            const int left = x - radius;
            const int bottom = y + std::min(radius, source.rows - 1 - y);
            const int right = x + std::min(radius, source.cols - 1 - x);
            for (int row = std::max(0, top); row <= bottom; ++row) {
                const auto* targetDepth = depth.ptr<uchar>(row);
                const auto* aperture = resized.ptr<uchar>(row - top);
                auto* target = total.ptr<cv::Vec3d>(row);
                auto* weight = weights.ptr<double>(row);
                for (int col = std::max(0, left); col <= right; ++col) {
                    if (targetDepth[col] < value + deviation[0]) {
                        const double contribution = aperture[col - left] / 255.0;
                        target[col] += contribution * color;
                        weight[col] += contribution;
                    }
                }
            }
        }
    }
    cv::parallel_for_(cv::Range(0, source.rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            auto* row = total.ptr<cv::Vec3d>(y);
            const auto* weight = weights.ptr<double>(y);
            for (int x = 0; x < source.cols; ++x) {
                row[x] /= weight[x];
            }
        }
    });
    cv::pow(total, 1.0 / 3, total);
    total.convertTo(total, CV_8U);
    return total;
}
