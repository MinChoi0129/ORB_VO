#pragma once
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <sophus/se3.hpp>
#include <vector>

// ORB 특징점 추출 파라미터
static constexpr int ORB_NUM_FEATURES = 2000;

// 스테레오 매칭 파라미터
static constexpr float STEREO_EPIPOLAR_THRESHOLD =
    1.0f;  // 에피폴라 제약 조건 y좌표 허용 오차 (픽셀)
static constexpr float MINIMUM_DISPARITY = 2.0f;  // 유효한 시차 최소값 (픽셀)

// PnP RANSAC 파라미터
static constexpr int MIN_PNP_MATCHES = 10;  // PnP 실행을 위한 최소 매칭 수
static constexpr int RANSAC_MAX_ITERATIONS = 100;  // RANSAC 최대 반복 횟수
static constexpr float RANSAC_REPROJECTION_ERROR =
    4.0f;  // RANSAC 재투영 오차 임계값 (픽셀)
static constexpr double RANSAC_CONFIDENCE = 0.99;  // RANSAC 신뢰도

class Frame {
   public:
    Frame() = default;
    Frame(const cv::Mat& img_left, const cv::Mat& img_right, double timestamp);

    // 특징점 추출
    void extractFeatures();

    // 좌우 이미지 간 스테레오 매칭
    void computeStereoMatches();

    // 매칭 결과로 3D 포인트 삼각측량
    void compute3DPoints(const cv::Mat& K, float baseline);

    // PnP를 이용한 포즈 추정 (이전 프레임의 3D 포인트와 현재 프레임의 2D 매칭)
    bool estimatePosePnP(const Frame& ref_frame, const cv::Mat& K);

    void setPose(const Sophus::SE3f& pose);
    Sophus::SE3f getPose() const;

   public:
    // 타임스탬프
    double timestamp_;

    // 카메라 포즈 (World -> Camera 변환)
    Sophus::SE3f pose_;

    // 스테레오 이미지
    cv::Mat image_left_;
    cv::Mat image_right_;

    // ORB 특징점 및 디스크립터
    std::vector<cv::KeyPoint> keypoints_left_;
    std::vector<cv::KeyPoint> keypoints_right_;
    cv::Mat descriptors_left_;
    cv::Mat descriptors_right_;

    // 스테레오 매칭 결과
    std::vector<cv::DMatch> stereo_matches_;

    // 카메라 좌표계 기준 3D 포인트
    std::vector<cv::Point3f> points_3d_;

   private:
    // ORB 추출기 및 매처
    cv::Ptr<cv::ORB> orb_extractor_;
    cv::BFMatcher bf_matcher_;
};
