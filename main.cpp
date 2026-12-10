#include "bokeh_utils.h"

#include <opencv2/imgcodecs.hpp>

#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

void print_help() {
    std::cout <<
        "Usage: bokeh_from_depth --source IMAGE --depth IMAGE --kernel IMAGE --output IMAGE\n"
        "  --focus VALUE           Focal plane in [0,1] (default 0.4, 0 is near)\n"
        "  --aperture VALUE        Depth-of-field multiplier >= 0 (default 1)\n"
        "  --blur-strength VALUE   Circle-of-confusion multiplier >= 0 (default 0.03)\n"
        "  --threads N             OpenCV worker count (default OpenCV setting)\n"
        "  --help                  Show this help\n";
}

double parse_double(const std::string& text) {
    std::size_t end = 0;
    const double value = std::stod(text, &end);
    if (end != text.size()) {
        throw std::invalid_argument("Invalid number: " + text);
    }
    return value;
}

int parse_threads(std::string_view text) {
    int value = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value < 1) {
        throw std::invalid_argument("--threads requires a positive integer");
    }
    return value;
}

cv::Mat read_image(const std::string& path, int mode) {
    auto image = cv::imread(path, mode | cv::IMREAD_IGNORE_ORIENTATION);
    if (image.empty()) {
        throw std::runtime_error("Cannot read image: " + path);
    }
    return image;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        print_help();
        return 0;
    }

    try {
        std::string sourcePath, depthPath, kernelPath, outputPath;
        BokehOptions options;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (++i == argc || std::string_view(argv[i]).substr(0, 2) == "--") {
                throw std::invalid_argument("Missing value for " + flag);
            }
            const std::string value = argv[i];
            if (flag == "--source") {
                sourcePath = value;
            } else if (flag == "--depth") {
                depthPath = value;
            } else if (flag == "--kernel") {
                kernelPath = value;
            } else if (flag == "--output") {
                outputPath = value;
            } else if (flag == "--focus") {
                options.focus = parse_double(value);
            } else if (flag == "--aperture") {
                options.aperture = parse_double(value);
            } else if (flag == "--blur-strength") {
                options.blurStrength = parse_double(value);
            } else if (flag == "--threads") {
                cv::setNumThreads(parse_threads(value));
            } else {
                throw std::invalid_argument("Unknown option: " + flag);
            }
        }
        if (sourcePath.empty() || depthPath.empty() || kernelPath.empty() || outputPath.empty()) {
            throw std::invalid_argument("--source, --depth, --kernel, and --output are required (see --help)");
        }

        const auto source = read_image(sourcePath, cv::IMREAD_COLOR);
        const auto depth = read_image(depthPath, cv::IMREAD_GRAYSCALE);
        const auto kernel = read_image(kernelPath, cv::IMREAD_GRAYSCALE);
        const auto start = std::chrono::steady_clock::now();
        const auto image = render_bokeh(source, depth, kernel, options);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        if (!cv::imwrite(outputPath, image)) {
            throw std::runtime_error("Cannot write image: " + outputPath);
        }
        std::cout << image.cols << 'x' << image.rows << " rendered in " << std::fixed
                  << std::setprecision(6) << elapsed.count() << " s\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
