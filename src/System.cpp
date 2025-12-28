#include "System.h"

#include <iostream>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/persistence.hpp>
#include <stdexcept>
#include <string>

#include "Tracking.h"
#include "Visualizer.h"

System::System(const std::string& config_path) {
    loadConfig(config_path);

    visualizer_ = std::make_unique<Visualizer>();
    tracker_ = std::make_unique<Tracking>(visualizer_.get(), K_, baseline_);

    visualizer_->run();
}

System::~System() { visualizer_->requestFinish(); }

Sophus::SE3f System::processStereo(const cv::Mat& img_left,
                                   const cv::Mat& img_right,
                                   double timestamp) {
    return tracker_->run(img_left, img_right, timestamp);
}

void System::loadConfig(const std::string& config_path) {
    cv::FileStorage fs(config_path, cv::FileStorage::READ);

    if (!fs.isOpened()) {
        throw std::runtime_error("설정 파일을 열 수 없습니다: " + config_path);
    }

    fs["Camera.fx"] >> fx_;
    fs["Camera.fy"] >> fy_;
    fs["Camera.cx"] >> cx_;
    fs["Camera.cy"] >> cy_;
    fs["Camera.baseline"] >> baseline_;

    fs.release();

    // 파라미터 유효성 검증
    if (fx_ <= 0 || fy_ <= 0) {
        throw std::runtime_error(
            "유효하지 않은 초점 거리: fx=" + std::to_string(fx_) +
            ", fy=" + std::to_string(fy_));
    }
    if (cx_ <= 0 || cy_ <= 0) {
        throw std::runtime_error(
            "유효하지 않은 주점: cx=" + std::to_string(cx_) +
            ", cy=" + std::to_string(cy_));
    }
    if (baseline_ <= 0) {
        throw std::runtime_error("유효하지 않은 베이스라인: " +
                                 std::to_string(baseline_));
    }

    K_ = (cv::Mat_<float>(3, 3) << fx_, 0, cx_, 0, fy_, cy_, 0, 0, 1);

    std::cout << "카메라 설정 로드 완료: fx=" << fx_ << ", fy=" << fy_
              << ", cx=" << cx_ << ", cy=" << cy_ << ", baseline=" << baseline_
              << std::endl;
}
