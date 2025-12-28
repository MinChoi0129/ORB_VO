#pragma once

#include <pangolin/pangolin.h>

#include <atomic>
#include <mutex>
#include <opencv2/core.hpp>
#include <sophus/se3.hpp>
#include <thread>
#include <vector>

class Visualizer {
   public:
    Visualizer();
    ~Visualizer();

    // 시각화 스레드 시작
    void run();

    // 종료 요청 및 확인
    void requestFinish();
    bool isFinished() const;

    // 데이터 업데이트
    void updatePose(const Sophus::SE3f& pose);
    void updateImages(const cv::Mat& img_left, const cv::Mat& img_right);
    void updatePoints(const std::vector<cv::Point3f>& points,
                      const Sophus::SE3f& pose);
    void updateStereoMatches(const std::vector<cv::KeyPoint>& keypoints_left,
                             const std::vector<cv::KeyPoint>& keypoints_right,
                             const std::vector<cv::DMatch>& matches);

   private:
    // 렌더링 메서드
    void viewerThread();
    void initializePangolin(pangolin::OpenGlRenderState& s_cam);
    void drawWorldAxes();
    void drawCurrentCamera(const Sophus::SE3f& pose);
    void drawTrajectory();
    void drawPoints();

    // 스테레오 시각화 헬퍼 메서드
    void showStereoMatchingResult();
    cv::Mat ensureColorImage(const cv::Mat& image);
    void drawStereoMatches(cv::Mat& stereo_view, int offset_x);
    void drawEpipolarLines(cv::Mat& stereo_view);

   private:
    // 스레드 관련
    std::thread viewer_thread_;
    std::atomic<bool> finish_requested_;
    std::atomic<bool> is_finished_;

    // 포즈 관련
    std::mutex pose_mutex_;
    Sophus::SE3f current_pose_;
    std::vector<Sophus::SE3f> trajectory_;

    // 3D 포인트 관련
    std::mutex points_mutex_;
    std::vector<Eigen::Vector3f> world_points_;

    // 이미지 관련
    std::mutex image_mutex_;
    cv::Mat image_left_;
    cv::Mat image_right_;
    std::vector<cv::KeyPoint> keypoints_left_;
    std::vector<cv::KeyPoint> keypoints_right_;
    std::vector<cv::DMatch> stereo_matches_;
    bool has_new_image_;

    // UI 상태
    bool follow_camera_;
    bool show_points_;

    // Pangolin 핸들러
    pangolin::Handler3D* handler_3d_;

    // 카메라 렌더링 상수
    static constexpr float CAMERA_SIZE = 1.0f;
    static constexpr float CAMERA_LINE_WIDTH = 4.0f;
    static constexpr float POINT_SIZE = 2.0f;
    static constexpr float TRAJECTORY_LINE_WIDTH = 3.0f;

    // 윈도우 설정
    static constexpr int WINDOW_WIDTH = 1024;
    static constexpr int WINDOW_HEIGHT = 768;

    // 카메라 추적 파라미터
    static constexpr float FOLLOW_CAMERA_DISTANCE = 15.0f;  // 카메라 뒤 거리
    static constexpr float FOLLOW_CAMERA_HEIGHT = 5.0f;     // 카메라 위 높이

    // 스테레오 시각화 파라미터
    static constexpr float MAX_DISPARITY_FOR_COLOR =
        100.0f;  // 색상 정규화용 최대 시차
    static constexpr int MATCH_LINE_DISPLAY_STEP = 5;  // 매칭 라인 표시 간격
    static constexpr int EPIPOLAR_LINE_SPACING =
        50;  // 에피폴라 라인 간격 (픽셀)

    // 스레드 파라미터
    static constexpr int VIEWER_THREAD_SLEEP_MS = 10;
};
