#include <algorithm>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <thread>
#include <vector>

#include "System.h"

namespace fs = std::filesystem;

// 시그널 처리
std::unique_ptr<System> g_system;
volatile std::sig_atomic_t g_shutdown_requested = 0;

void signalHandler(int signum) {
    (void)signum;
    g_shutdown_requested = 1;
}

// 타임스탬프 파일 로드
std::vector<double> loadTimestamps(const std::string& filepath) {
    std::vector<double> timestamps;
    std::ifstream file(filepath);

    if (!file.is_open()) {
        std::cerr << "경고: 타임스탬프 파일을 열 수 없습니다: " << filepath
                  << std::endl;
        return timestamps;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty()) {
            timestamps.push_back(std::stod(line));
        }
    }

    return timestamps;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "사용법: ./run_stereo_kitti <KITTI_시퀀스_경로> "
                     "<YAML_설정_경로>"
                  << std::endl;
        return 1;
    }

    // 시그널 핸들러 등록
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);

    std::string sequence_path = argv[1];
    std::string config_path = argv[2];

    // 이미지 폴더 경로
    std::string left_folder = sequence_path + "/image_0/";
    std::string right_folder = sequence_path + "/image_1/";
    std::string timestamp_file = sequence_path + "/times.txt";

    // 폴더 존재 확인
    if (!fs::exists(left_folder) || !fs::exists(right_folder)) {
        std::cerr << "오류: image_0/ 또는 image_1/ 폴더를 찾을 수 없습니다: "
                  << sequence_path << std::endl;
        return 1;
    }

    // 타임스탬프 로드
    std::vector<double> timestamps = loadTimestamps(timestamp_file);

    // VO 시스템 초기화
    g_system = std::make_unique<System>(config_path);

    // 이미지 파일 목록 수집
    std::vector<std::string> filenames;
    try {
        for (const auto& entry : fs::directory_iterator(left_folder)) {
            if (entry.path().extension() == ".png") {
                filenames.push_back(entry.path().filename().string());
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "오류: 디렉토리 읽기 실패: " << e.what() << std::endl;
        return 1;
    }

    std::sort(filenames.begin(), filenames.end());

    std::cout << "시퀀스: " << sequence_path << std::endl;
    std::cout << "프레임 수: " << filenames.size()
              << ", 타임스탬프 수: " << timestamps.size() << std::endl;
    std::cout << "처리 시작... (Ctrl+C로 중단)" << std::endl;

    for (size_t i = 0; i < filenames.size() && !g_shutdown_requested; i++) {
        cv::Mat img_left =
            cv::imread(left_folder + filenames[i], cv::IMREAD_GRAYSCALE);
        cv::Mat img_right =
            cv::imread(right_folder + filenames[i], cv::IMREAD_GRAYSCALE);

        if (img_left.empty() || img_right.empty()) {
            std::cerr << "이미지 로드 실패: " << filenames[i] << std::endl;
            break;
        }

        double timestamp = (i < timestamps.size()) ? timestamps[i] : (double)i;

        g_system->processStereo(img_left, img_right, timestamp);

        // 다음 프레임까지 대기
        if (i + 1 < timestamps.size() && !g_shutdown_requested) {
            double dt = timestamps[i + 1] - timestamps[i];
            if (dt > 0) {
                std::this_thread::sleep_for(
                    std::chrono::milliseconds(static_cast<int>(dt * 1000)));
            }
        }
    }

    if (g_shutdown_requested) {
        std::cout << "\n종료 요청. 정리 중..." << std::endl;
    } else {
        std::cout << "처리 완료." << std::endl;
        std::cout << "종료하려면 아무 키나 누르세요..." << std::endl;
        std::cin.get();
    }

    g_system.reset();

    std::cout << "정리 완료." << std::endl;
    return 0;
}
