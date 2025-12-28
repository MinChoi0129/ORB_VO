#pragma once
#include <memory>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>
#include <string>

class Tracking;
class Visualizer;

class System {
   public:
    System(const std::string& config_path);
    ~System();

    // 스테레오 이미지 처리 및 포즈 반환
    Sophus::SE3f processStereo(const cv::Mat& img_left,
                               const cv::Mat& img_right,
                               double timestamp);

   private:
    void loadConfig(const std::string& config_path);

   private:
    // 모듈
    std::unique_ptr<Visualizer> visualizer_;
    std::unique_ptr<Tracking> tracker_;

    // 카메라 내부 파라미터
    float fx_, fy_, cx_, cy_;
    cv::Mat K_;

    // 스테레오 베이스라인
    float baseline_;
};
