#include <pcap.h>
#include <unordered_map>
#include <vector>
#include <string>
#include <tuple>
#include <iostream>
#include <netinet/ip.h>
#include <netinet/if_ether.h>
#include <netinet/udp.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <utility>

#include <cmath>
#include <numeric>
#include <algorithm>  

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// 判断是否是内网 IP
bool is_private_ip(const std::string& ip) {
    in_addr addr;
    inet_aton(ip.c_str(), &addr);
    uint32_t ip_val = ntohl(addr.s_addr);

    // 内网 IP 范围
    return (ip_val >= 0x0A000000 && ip_val <= 0x0AFFFFFF) ||           // 10.0.0.0/8
           (ip_val >= 0xAC100000 && ip_val <= 0xAC1FFFFF) ||           // 172.16.0.0/12
           (ip_val >= 0xC0A80000 && ip_val <= 0xC0A8FFFF);             // 192.168.0.0/16
}

// 判断是否是IPv4包（检查EtherType字段）
bool is_ipv4(const u_char *packet_data) {
    // 如果EtherType是0x0800，表示IPv4
    return (packet_data[12] == 0x08 && packet_data[13] == 0x00);
}

// 判断VLAN头的长度并返回是否为IPv4包
std::tuple<int, bool> get_vlan_length_and_ipv4(const u_char *packet_data) {
    // 默认返回0字节VLAN头和是否IPv4
    int vlan_length = 0;
    bool ipv4 = false;

    // 检查EtherType字段是否匹配VLAN类型
    // EtherType字段位置：第13和14字节（16位）
    if (packet_data[12] == 0x81 && packet_data[13] == 0x00) {
        // 802.1Q VLAN（标准VLAN） - 4字节
        vlan_length = 4;
    }
    else if (packet_data[12] == 0x88 && packet_data[13] == 0xA8) {
        // QinQ VLAN（嵌套VLAN） - 8字节（外部+内部）
        vlan_length = 8;
    }

    // 检查是否为IPv4包
    // 如果没有VLAN头，则EtherType位于第13、14字节，如果是IPv4，应该是0x0800
    if (vlan_length == 0 && is_ipv4(packet_data)) {
        ipv4 = true;
    }
    // 如果有VLAN头，则检查VLAN头后的EtherType，位于第13 + VLAN长度的字节
    else if (vlan_length > 0 && is_ipv4(packet_data + vlan_length)) {
        ipv4 = true;
    }

    return std::make_tuple(vlan_length, ipv4);
}

// 五元组结构
struct FlowKey {
    std::string src_ip;
    uint16_t src_port;
    std::string dst_ip;
    uint16_t dst_port;
    uint8_t protocol;


    bool operator==(const FlowKey& other) const {
        return (src_ip == other.src_ip && src_port == other.src_port &&
                dst_ip == other.dst_ip && dst_port == other.dst_port &&
                protocol == other.protocol) ||
               (src_ip == other.dst_ip && src_port == other.dst_port &&
                dst_ip == other.src_ip && dst_port == other.src_port &&
                protocol == other.protocol);
    }

    struct Hash {
        std::size_t operator()(const FlowKey& k) const {
            // 将源地址和目标地址按字典顺序排列
            std::string ip1 = k.src_ip < k.dst_ip ? k.src_ip : k.dst_ip;
            std::string ip2 = k.src_ip < k.dst_ip ? k.dst_ip : k.src_ip;

            // 将源端口和目标端口按字典顺序排列
            uint16_t port1 = k.src_ip < k.dst_ip ? k.src_port : k.dst_port;
            uint16_t port2 = k.src_ip < k.dst_ip ? k.dst_port : k.src_port;

            // 使用哈希函数计算各个字段的哈希值
            std::size_t h1 = std::hash<std::string>()(ip1);
            std::size_t h2 = std::hash<uint16_t>()(port1);
            std::size_t h3 = std::hash<std::string>()(ip2);
            std::size_t h4 = std::hash<uint16_t>()(port2);
            std::size_t h5 = std::hash<uint8_t>()(k.protocol);

            // 使用乘法加权来组合
            return h1 ^ (h2 * 31) ^ (h3 * 17) ^ (h4 * 13) ^ (h5 * 7);
        }
    };

    void print() const {
        std::cout << src_ip << ":" << src_port << " -> " << dst_ip << ":" << dst_port << "    protocol: " << protocol << std::endl;
    }
};

// 统计量
struct Statistics{
    // appscanner 18特征
    double min_value;
    double max_value;
    double mean;
    double median_absolute_deviation;
    double standard_deviation;
    double variance;
    double skewness;
    double kurtosis;
    std::vector<double> percentiles;
    size_t count;
    double sum_sizes;
    
    // 融合特征
    double sum_intervals;
    double iat_mean;
    double iat_max;
    double iat_min;
    double iat_std;
    double flow_bytes_per_sec;
    double flow_pkts_per_sec;

    Statistics()
        : min_value(0), max_value(0), mean(0), median_absolute_deviation(0),
          standard_deviation(0), variance(0), skewness(0), kurtosis(0), count(0),
          sum_sizes(0), sum_intervals(0), iat_mean(0), iat_max(0), iat_min(0),
          iat_std(0), flow_bytes_per_sec(0), flow_pkts_per_sec(0) {}

    void print() const {
        std::cout << "[Statistic]" << std::endl;
        std::cout << "Min: " << min_value << std::endl;
        std::cout << "Max: " << max_value << std::endl;
        std::cout << "Mean: " << mean << std::endl;
        std::cout << "Median Absolute Deviation: " << median_absolute_deviation << std::endl;
        std::cout << "Standard Deviation: " << standard_deviation << std::endl;
        std::cout << "Variance: " << variance << std::endl;
        std::cout << "Skewness: " << skewness << std::endl;
        std::cout << "Kurtosis: " << kurtosis << std::endl;
        std::cout << "Percentiles: ";
        for (auto p : percentiles) {
            std::cout << p << " ";
        }
        std::cout << std::endl;
        std::cout << "Count: " << count << std::endl;
        std::cout << "Sum of Sizes: " << sum_sizes << std::endl;
        std::cout << "Sum of Intervals: " << sum_intervals << std::endl;
        std::cout << "IAT Mean: " << iat_mean << std::endl;
        std::cout << "IAT Max: " << iat_max << std::endl;
        std::cout << "IAT Min: " << iat_min << std::endl;
        std::cout << "IAT Std Dev: " << iat_std << std::endl;
        std::cout << "Flow Bytes per Sec: " << flow_bytes_per_sec << std::endl;
        std::cout << "Flow Packets per Sec: " << flow_pkts_per_sec << std::endl;
    }
};

// 有方向的流
struct DirectionalInfo {
    timeval positive_start_time;
    std::vector<double> positive_intervals;
    std::vector<int> positive_sizes;
    Statistics positive_statistics;
    std::vector<uint16_t> positive_wnd_sizes;

    timeval negative_start_time;
    std::vector<double> negative_intervals;
    std::vector<int> negative_sizes;
    Statistics negative_statistics;
    std::vector<uint16_t> negative_wnd_sizes;

    void print() const {
        // 打印正向流信息
        std::cout << "Positive Flow:" << std::endl;
        // std::cout << "  Start Time: " << positive_start_time.tv_sec << "." << positive_start_time.tv_usec << std::endl;
        std::cout << "  Intervals: ";
        for (const auto& interval : positive_intervals) {
            std::cout << interval << " ";
        }
        std::cout << std::endl;
        std::cout << "  Sizes: ";
        for (const auto& size : positive_sizes) {
            std::cout << size << " ";
        }
        std::cout << std::endl;
        std::cout << "  Window Sizes: ";
        for (const auto& wnd_size : positive_wnd_sizes) {
            std::cout << wnd_size << " ";
        }
        std::cout << std::endl;
        positive_statistics.print();

        // 打印反向流信息
        std::cout << "Negative Flow:" << std::endl;
        // std::cout << "  Start Time: " << negative_start_time.tv_sec << "." << negative_start_time.tv_usec << std::endl;
        std::cout << "  Intervals: ";
        for (const auto& interval : negative_intervals) {
            std::cout << interval << " ";
        }
        std::cout << std::endl;
        std::cout << "  Sizes: ";
        for (const auto& size : negative_sizes) {
            std::cout << size << " ";
        }
        std::cout << std::endl;
        std::cout << "  Window Sizes: ";
        for (const auto& wnd_size : negative_wnd_sizes) {
            std::cout << wnd_size << " ";
        }
        std::cout << std::endl;
        negative_statistics.print();
    }
};

// 子流
struct SubFlow {
    timeval start_time;               // 起始时间
    std::vector<double> intervals;    // 时间间隔序列
    std::vector<int> sizes;           // 包大小序列，正负区分方向
    std::vector<uint16_t> wnd_sizes;   // TCP窗口大小

    DirectionalInfo directional_info;   // 分开上下行
    Statistics statistics;   // 统计信息

    double down_up_ratio;   // 下载和上传比例


    void print(int index) const {
        std::cout << "SubFlow " << index << " Information:" << std::endl;
        // std::cout << "  Start Time: " << start_time.tv_sec << "." << start_time.tv_usec << std::endl;
        
        std::cout << "  Intervals: ";
        for (const auto& interval : intervals) {
            std::cout << interval << " ";
        }
        std::cout << std::endl;

        std::cout << "  Sizes: ";
        for (const auto& size : sizes) {
            std::cout << size << " ";
        }
        std::cout << std::endl;

        std::cout << "  Window Sizes: ";
        for (const auto& wnd_size : wnd_sizes) {
            std::cout << wnd_size << " ";
        }
        std::cout << std::endl;

        directional_info.print();
        statistics.print();

        std::cout << " Down Up Ratio: " << down_up_ratio << std::endl;
    }
};


// 流信息，在子流结构的基础上加入子流信息向量
struct FlowInfo {
    timeval start_time;               // 起始时间
    std::vector<double> intervals;    // 时间间隔序列
    std::vector<int> sizes;           // 包大小序列，正负区分方向
    uint8_t protocol;                 // 协议号
    std::vector<uint16_t> wnd_sizes;   // TCP窗口大小

    DirectionalInfo directional_info;   // 分开上下行
    Statistics statistics;   // 统计信息

    double down_up_ratio;   // 下载和上传比例
    
    SubFlow current_flow;
    std::vector<SubFlow> sub_flows;    // 子流信息

    double avg_subflows_pkts;   // 子流平均包数
    double avg_subflows_bytes;  // 子流平均字节数
    double avg_subflows_fwd_pkts;   // 子流平均正向包数
    double avg_subflows_fwd_bytes;  // 子流平均正向字节数
    double avg_subflows_bwd_pkts;   // 子流平均反向包数
    double avg_subflows_bwd_bytes;  // 子流平均反向字节数
    std::vector<double> idle_time;  //空闲时间列表
    std::vector<double> active_time;    //活跃时间列表
    double idle_min;    // 空闲时间特征
    double idle_max;
    double idle_mean;
    double idle_std;
    double active_min;  // 活跃时间特征
    double active_max;
    double active_mean;
    double active_std;

    void print() const {
        std::cout << "Flow Information:" << std::endl;
        
        // 打印流的基本信息
        // std::cout << "  Start Time: " << start_time.tv_sec << "." << start_time.tv_usec << std::endl;
        
        std::cout << "  Intervals: ";
        for (const auto& interval : intervals) {
            std::cout << interval << " ";
        }
        std::cout << std::endl;

        std::cout << "  Sizes: ";
        for (const auto& size : sizes) {
            std::cout << size << " ";
        }
        std::cout << std::endl;

        std::cout << "  Protocol: " << static_cast<int>(protocol) << std::endl;

        std::cout << "  Window Sizes: ";
        for (const auto& wnd_size : wnd_sizes) {
            std::cout << wnd_size << " ";
        }
        std::cout << std::endl;

        // 打印方向性信息和统计数据
        directional_info.print();
        statistics.print();

        std::cout << " Down Up Ratio: " << down_up_ratio << std::endl;

        // 打印当前子流
        // std::cout << "Current Flow:" << std::endl;
        // current_flow.print();

        // 打印所有子流信息
        std::cout << "SubFlows:" << std::endl;
        int counter = 1;  // 初始化计数器为 1
        for (const auto& sub_flow : sub_flows) {
            sub_flow.print(counter);  // 打印子流并传递计数器
            counter++;  // 递增计数器
        }
        
        std::cout << " Avg Subflows Pkts: " << avg_subflows_pkts << std::endl;
        
        std::cout << " Avg Subflows Bytes: " << avg_subflows_bytes << std::endl;

        std::cout << " Avg Subflows Forward Pkts: " << avg_subflows_fwd_pkts << std::endl;

        std::cout << " Avg Subflows Forward Bytes: " << avg_subflows_fwd_bytes << std::endl;

        std::cout << " Avg Subflows Backward Pkts: " << avg_subflows_bwd_pkts << std::endl;

        std::cout << " Avg Subflows Backward Bytes: " << avg_subflows_bwd_bytes << std::endl;

        std::cout << " Idle min: " << idle_min << std::endl;

        std::cout << " Idle max: " << idle_max << std::endl;

        std::cout << " Idle mean: " << idle_mean << std::endl;

        std::cout << " Idle std: " << idle_std << std::endl;

        std::cout << " Active min: " << active_min << std::endl;

        std::cout << " Active max: " << active_max << std::endl;

        std::cout << " Active mean: " << active_mean << std::endl;

        std::cout << " Active std: " << active_std << std::endl;
    }
};

// 计算中位数
double median(std::vector<int>& data) {
    size_t size = data.size();
    std::sort(data.begin(), data.end());
    if (size % 2 == 0) {
        return (data[size / 2 - 1] + data[size / 2]) / 2.0;
    } else {
        return data[size / 2];
    }
}

// 计算百分位数
double percentile(const std::vector<int>& data, double p) {
    size_t index = static_cast<size_t>(p * (data.size() - 1));
    return data[index];
}

// 计算偏度
double skewness(const std::vector<int>& data, double mean, double stddev) {
    double skew = 0;
    if (stddev == 0) {
        return skew;
    }
    for (double value : data) {
        skew += std::pow((value - mean) / stddev, 3);
    }
    return skew / data.size();
}

// 计算峰度
double kurtosis(const std::vector<int>& data, double mean, double stddev) {
    double kurt = 0;
    if (stddev == 0) {
        return kurt;
    }
    for (double value : data) {
        kurt += std::pow((value - mean) / stddev, 4);
    }
    return kurt / data.size() - 3;
}

// 修改后的 median 函数，支持 double 类型的向量
template <typename T>
double median(std::vector<T>& data) {
    size_t size = data.size();
    std::sort(data.begin(), data.end());
    if (size % 2 == 0) {
        return (data[size / 2 - 1] + data[size / 2]) / 2.0;
    } else {
        return data[size / 2];
    }
}

// 计算通用统计特征
void set_statistics(const std::vector<double>& intervals, const std::vector<int>& directinoal_sizes, Statistics& statistic) {
    // 确保 sizes 非空
    if (directinoal_sizes.empty()) {
        statistic.count = 0;
        statistic.percentiles = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        return;
    }

    std::vector<int> sizes(directinoal_sizes.size());
    std::transform(directinoal_sizes.begin(), directinoal_sizes.end(), sizes.begin(), [](int val) {
        return std::abs(val);
    });

    // 计算元素个数
    statistic.count = sizes.size();

    // 计算最小值和最大值
    statistic.min_value = *std::min_element(sizes.begin(), sizes.end());
    statistic.max_value = *std::max_element(sizes.begin(), sizes.end());

    // 计算平均值
    statistic.mean = std::accumulate(sizes.begin(), sizes.end(), 0.0) / sizes.size();

    // 计算标准差和方差
    double sum_of_squares = 0;
    for (double value : sizes) {
        sum_of_squares += std::pow(value - statistic.mean, 2);
    }
    statistic.variance = sum_of_squares / sizes.size();
    statistic.standard_deviation = std::sqrt(statistic.variance);

    // 计算中位数绝对偏差 (MAD)
    std::vector<double> deviations;
    double median_value = median(sizes);
    for (double value : sizes) {
        deviations.push_back(std::fabs(value - median_value));
    }
    statistic.median_absolute_deviation = median(deviations);

    // 计算偏度
    statistic.skewness = skewness(sizes, statistic.mean, statistic.standard_deviation);

    // 计算峰度
    statistic.kurtosis = kurtosis(sizes, statistic.mean, statistic.standard_deviation);

    // 计算百分位数
    std::sort(sizes.begin(), sizes.end());
    statistic.percentiles.push_back(percentile(sizes, 0.10));
    statistic.percentiles.push_back(percentile(sizes, 0.20));
    statistic.percentiles.push_back(percentile(sizes, 0.30));
    statistic.percentiles.push_back(percentile(sizes, 0.40));
    statistic.percentiles.push_back(percentile(sizes, 0.50)); // 中位数
    statistic.percentiles.push_back(percentile(sizes, 0.60));
    statistic.percentiles.push_back(percentile(sizes, 0.70));
    statistic.percentiles.push_back(percentile(sizes, 0.80));
    statistic.percentiles.push_back(percentile(sizes, 0.90));

    // 计算 sum_sizes
    statistic.sum_sizes = std::accumulate(sizes.begin(), sizes.end(), 0.0);

    // 计算 intervals 的统计
    if (!intervals.empty()) {
        statistic.sum_intervals = std::accumulate(intervals.begin(), intervals.end(), 0.0);
        statistic.iat_mean = statistic.sum_intervals / intervals.size();
        statistic.iat_max = *std::max_element(intervals.begin(), intervals.end());
        statistic.iat_min = *std::min_element(intervals.begin(), intervals.end());

        double interval_sum_of_squares = 0;
        for (double interval : intervals) {
            interval_sum_of_squares += std::pow(interval - statistic.iat_mean, 2);
        }
        statistic.iat_std = std::sqrt(interval_sum_of_squares / intervals.size());

        // 计算 flow_bytes_per_sec 和 flow_pkts_per_sec
        if (statistic.sum_intervals > 0) {
            statistic.flow_bytes_per_sec = statistic.sum_sizes / statistic.sum_intervals;
            statistic.flow_pkts_per_sec = statistic.count / statistic.sum_intervals;
        }
    } else {
        statistic.iat_mean = statistic.iat_max = statistic.iat_min = 0;
        statistic.iat_std = statistic.sum_intervals = 0;
        statistic.flow_bytes_per_sec = statistic.flow_pkts_per_sec = 0;
    }
}

// 计算特殊流统计特征
void set_special_flow_statistics(FlowInfo& flow) {
    if ((flow.directional_info.negative_statistics.sum_sizes == 0) || (flow.directional_info.positive_statistics.sum_sizes == 0)) {
        flow.down_up_ratio = 0;
    }
    else {
        flow.down_up_ratio =  (flow.directional_info.negative_statistics.sum_sizes) / (flow.directional_info.positive_statistics.sum_sizes);
    }
    flow.avg_subflows_bytes = 0.0;
    flow.avg_subflows_pkts = 0.0;
    flow.avg_subflows_fwd_bytes = 0.0;
    flow.avg_subflows_fwd_pkts = 0.0;
    flow.avg_subflows_bwd_bytes = 0.0;
    flow.avg_subflows_bwd_pkts = 0.0;
    flow.idle_max = 0.0;
    flow.idle_min = 0.0;
    flow.idle_mean = 0.0;
    flow.idle_std = 0.0;
    flow.active_max = 0.0;
    flow.active_min = 0.0;
    flow.active_mean = 0.0;
    flow.active_std = 0.0;

    for (auto& sub_item : flow.sub_flows) {
        flow.avg_subflows_bytes += sub_item.statistics.sum_sizes;
        flow.avg_subflows_pkts += sub_item.statistics.count;
        flow.avg_subflows_fwd_bytes += sub_item.directional_info.positive_statistics.sum_sizes;
        flow.avg_subflows_fwd_pkts += sub_item.directional_info.positive_statistics.count;
        flow.avg_subflows_bwd_bytes += sub_item.directional_info.negative_statistics.sum_sizes;
        flow.avg_subflows_bwd_pkts += sub_item.directional_info.negative_statistics.count;
    }
    flow.avg_subflows_bytes /= flow.sub_flows.size();
    flow.avg_subflows_pkts /= flow.sub_flows.size();
    flow.avg_subflows_fwd_bytes /= flow.sub_flows.size();
    flow.avg_subflows_fwd_pkts /= flow.sub_flows.size();
    flow.avg_subflows_bwd_bytes /= flow.sub_flows.size();
    flow.avg_subflows_bwd_pkts /= flow.sub_flows.size();

    for (const SubFlow& subFlow : flow.sub_flows) {
        double subflow_active_time = std::accumulate(subFlow.intervals.begin(), subFlow.intervals.end(), 0.0);
        flow.active_time.push_back(subflow_active_time);
    }
    if (flow.idle_time.size() > 0) {
        double sum_idle;
        sum_idle = std::accumulate(flow.idle_time.begin(), flow.idle_time.end(), 0.0);
        flow.idle_min = *std::min_element(flow.idle_time.begin(), flow.idle_time.end());
        flow.idle_max = *std::max_element(flow.idle_time.begin(), flow.idle_time.end()); 
        flow.idle_mean = sum_idle / flow.idle_time.size();
        double interval_sum_of_squares = 0;
        for (double interval : flow.idle_time) {
            interval_sum_of_squares += std::pow(interval - flow.idle_mean, 2);
        }
        flow.idle_std = std::sqrt(interval_sum_of_squares / flow.idle_time.size());
    }
    double sum_active;
    sum_active = std::accumulate(flow.active_time.begin(), flow.active_time.end(), 0.0);
    flow.active_min = *std::min_element(flow.active_time.begin(), flow.active_time.end());
    flow.active_max = *std::max_element(flow.active_time.begin(), flow.active_time.end());
    flow.active_mean = sum_active / flow.active_time.size();
    double interval_sum_of_squares = 0;
        for (double interval : flow.active_time) {
            interval_sum_of_squares += std::pow(interval - flow.active_mean, 2);
        }
    flow.active_std = std::sqrt(interval_sum_of_squares / flow.active_time.size());
}

// 计算特殊子流统计特征
void set_special_subflow_statistics(SubFlow& flow) {
    if ((flow.directional_info.negative_statistics.sum_sizes == 0) || (flow.directional_info.positive_statistics.sum_sizes == 0)) {
        flow.down_up_ratio = 0;
        return;
    }
    flow.down_up_ratio =  (flow.directional_info.negative_statistics.sum_sizes) / (flow.directional_info.positive_statistics.sum_sizes);
}

// 转换 IP 地址
std::string ip_to_string(uint32_t ip) {
    return std::to_string((ip >> 24) & 0xFF) + "." +
           std::to_string((ip >> 16) & 0xFF) + "." +
           std::to_string((ip >> 8) & 0xFF) + "." +
           std::to_string(ip & 0xFF);
}

// 比较 IP 地址，用于确定方向
bool is_positive_direction(const std::string& src_ip, const std::string& dst_ip) {
    bool src_private = is_private_ip(src_ip);
    bool dst_private = is_private_ip(dst_ip);

    if (src_private && !dst_private) return true;
    if (!src_private && dst_private) return false;
    return src_ip < dst_ip; // 两者同为内网或同为公网时，按字典序判断
}

// 处理 PCAP 文件
std::unordered_map<FlowKey, FlowInfo, FlowKey::Hash> process_pcap(const std::string& file_path, bool has_ethernet_header) {
    char errbuf[PCAP_ERRBUF_SIZE];
    pcap_t* handle;


    handle = pcap_open_offline_with_tstamp_precision(file_path.c_str(), PCAP_TSTAMP_PRECISION_NANO, errbuf);


    if (!handle) {
        throw std::runtime_error("Failed to open pcap file: " + std::string(errbuf));
    }

    std::unordered_map<FlowKey, FlowInfo, FlowKey::Hash> flows;

    struct pcap_pkthdr* header;
    const u_char* packet;

    while (pcap_next_ex(handle, &header, &packet) >= 0) {
        const u_char* ip_header_start;
    
        if (has_ethernet_header) {
            // 根据是否有以太网头，设置 IP 头的起始偏移
            // 对于有以太网头的包，检查是否有vlan
            auto [vlan_len, is_ipv4] = get_vlan_length_and_ipv4(packet);
            ip_header_start = packet + sizeof(struct ether_header) + vlan_len;
            
            // std::cout << vlan_len << is_ipv4 << std::endl;

            if (!is_ipv4) {
                continue;
            }
        }
        else {
            // 假设没以太网头的包均为ipv4
            ip_header_start = packet;
        }

        const struct ip* ip_header = (struct ip*)ip_header_start;

        std::string src_ip = ip_to_string(ntohl(ip_header->ip_src.s_addr));
        std::string dst_ip = ip_to_string(ntohl(ip_header->ip_dst.s_addr));
        uint8_t protocol = ip_header->ip_p;

        uint16_t src_port = 0, dst_port = 0;

        uint16_t window_size = 0;

        // 提取 TCP/UDP 端口号或处理其他协议
        if (protocol == IPPROTO_TCP) {
            const struct tcphdr* tcp_header = (struct tcphdr*)((u_char*)ip_header + (ip_header->ip_hl * 4));
            src_port = ntohs(tcp_header->source);
            dst_port = ntohs(tcp_header->dest);
            window_size = ntohs(tcp_header->window); // TCP 窗口大小字段
        } else if (protocol == IPPROTO_UDP) {
            const struct udphdr* udp_header = (struct udphdr*)((u_char*)ip_header + (ip_header->ip_hl * 4));
            src_port = ntohs(udp_header->source);
            dst_port = ntohs(udp_header->dest);
        }

        FlowKey key{src_ip, src_port, dst_ip, dst_port, protocol};
        size_t size = header->caplen;

        // 确定包的方向
        bool positive = is_positive_direction(src_ip, dst_ip);
        int directional_size = positive ? size : -static_cast<int>(size);

        // 检查流是否已存在，如果不存在，初始化流信息
        if (flows.find(key) == flows.end()) {
            flows[key] = FlowInfo{header->ts, {}, {}, protocol, {}};
        }

        FlowInfo& info = flows[key];

        // 计算时间间隔
        if (!info.sizes.empty()) {
            double interval;
            interval = (header->ts.tv_sec - info.start_time.tv_sec) + (header->ts.tv_usec - info.start_time.tv_usec) / 1e9;
            if ((protocol == IPPROTO_TCP && interval >= 5) || (protocol == IPPROTO_UDP && interval >= 120)) {
                // 分割子流
                // if (!info.sub_flows.empty()) {
                //     // 去除首个间隔
                //     info.current_flow.directional_info.positive_intervals.erase(info.current_flow.directional_info.positive_intervals.begin());
                //     info.current_flow.directional_info.negative_intervals.erase(info.current_flow.directional_info.negative_intervals.begin());
                // }
                info.sub_flows.push_back(info.current_flow);
                // 清空
                info.current_flow = SubFlow();
                info.idle_time.push_back(interval);
            }
            else {
                info.current_flow.intervals.push_back(interval);
            }
            info.intervals.push_back(interval);
        }
        // 更新流的开始时间
        info.start_time = header->ts;
        info.current_flow.start_time = header->ts;

        // 处理正向时间间隔
        if (directional_size > 0 && !info.directional_info.positive_sizes.empty()) {
            double positive_interval;
            positive_interval = (header->ts.tv_sec - info.directional_info.positive_start_time.tv_sec) + (header->ts.tv_usec - info.directional_info.positive_start_time.tv_usec) / 1e9;
            info.directional_info.positive_intervals.push_back(positive_interval);

            if (!(info.current_flow.directional_info.positive_sizes.empty())) {
                info.current_flow.directional_info.positive_intervals.push_back(positive_interval);
            }
            
            info.directional_info.positive_start_time = header->ts;
            info.current_flow.directional_info.positive_start_time = header->ts;
        }
        else if (info.directional_info.positive_sizes.empty()) {
            info.directional_info.positive_start_time = header->ts;
        }

        // 处理负向时间间隔
        if (directional_size < 0 && !info.directional_info.negative_sizes.empty()) {
            double negative_interval;
            negative_interval = (header->ts.tv_sec - info.directional_info.negative_start_time.tv_sec) + (header->ts.tv_usec - info.directional_info.negative_start_time.tv_usec) / 1e9;
            info.directional_info.negative_intervals.push_back(negative_interval);

            if (!(info.current_flow.directional_info.negative_sizes.empty())) {
                info.current_flow.directional_info.negative_intervals.push_back(negative_interval);
            }

            info.directional_info.negative_start_time = header->ts;
            info.current_flow.directional_info.negative_start_time = header->ts;
        }
        else if (info.directional_info.negative_sizes.empty()) {
            info.directional_info.negative_start_time = header->ts;
        }

        // 记录包的大小（正负区分方向）
        info.sizes.push_back(directional_size);
        info.current_flow.sizes.push_back(directional_size);

        // 更新窗口大小
        info.wnd_sizes.push_back(window_size);
        info.current_flow.wnd_sizes.push_back(window_size);

        // （正方向）
        if (directional_size > 0){
            info.directional_info.positive_sizes.push_back(directional_size);
            info.directional_info.positive_wnd_sizes.push_back(window_size);
            info.current_flow.directional_info.positive_sizes.push_back(directional_size);
            info.current_flow.directional_info.positive_wnd_sizes.push_back(window_size);
        }
        // （负方向）
        if (directional_size < 0){
            info.directional_info.negative_sizes.push_back(directional_size);
            info.directional_info.negative_wnd_sizes.push_back(window_size);
            info.current_flow.directional_info.negative_sizes.push_back(directional_size);
            info.current_flow.directional_info.negative_wnd_sizes.push_back(window_size);
        }

    }
    pcap_close(handle);

    // 读取完毕，计算统计量
    for (auto& item : flows) {
        set_statistics(item.second.intervals, item.second.sizes, item.second.statistics);
        set_statistics(item.second.directional_info.positive_intervals, item.second.directional_info.positive_sizes, item.second.directional_info.positive_statistics);
        set_statistics(item.second.directional_info.negative_intervals, item.second.directional_info.negative_sizes, item.second.directional_info.negative_statistics); 

        // 将最后一个子流加入向量结尾
        // item.second.current_flow.directional_info.positive_intervals.erase(item.second.current_flow.directional_info.positive_intervals.begin());
        // item.second.current_flow.directional_info.negative_intervals.erase(item.second.current_flow.directional_info.negative_intervals.begin());
        item.second.sub_flows.push_back(item.second.current_flow);

        for (auto& sub_item : item.second.sub_flows) {
            set_statistics(sub_item.intervals, sub_item.sizes, sub_item.statistics);
            set_statistics(sub_item.directional_info.positive_intervals, sub_item.directional_info.positive_sizes, sub_item.directional_info.positive_statistics);
            set_statistics(sub_item.directional_info.negative_intervals, sub_item.directional_info.negative_sizes, sub_item.directional_info.negative_statistics); 
            // 计算子流非通用统计特征
            set_special_subflow_statistics(sub_item);
        }   
        // 计算流非通用统计特征
        set_special_flow_statistics(item.second);
    }   
    return flows;
}

std::pair<std::vector<std::vector<double>>, std::vector<std::vector<int>>> genarate_features_vector(const std::string& file_path, bool has_ethernet_header) {
    std::unordered_map<FlowKey, FlowInfo, FlowKey::Hash> flows = process_pcap(file_path, has_ethernet_header);
    std::vector<std::vector<double>> flow_samples;
    std::vector<std::vector<int>> sizes_list;
    for (auto& item : flows) {
        const FlowInfo& flow = item.second;
        if (flow.statistics.count < 5) {
            continue;
        }
        std::vector<double> features = {
            flow.statistics.variance,  // 1: var of flows
            flow.statistics.skewness,  // 2: skew of flows
            flow.statistics.kurtosis,  // 3: kurtosis of flows
            flow.directional_info.positive_statistics.variance,  // 4: var of fwd
            flow.directional_info.positive_statistics.skewness,  // 5: skew of fwd
            flow.directional_info.positive_statistics.kurtosis,  // 6: kurtosis of fwd
            flow.directional_info.negative_statistics.variance,  // 7: var of bwd
            flow.directional_info.negative_statistics.skewness,  // 8: skew of bwd
            flow.directional_info.negative_statistics.kurtosis,  // 9: kurtosis of bwd
            flow.statistics.percentiles[0],  // 10: the index of 10% value
            flow.directional_info.positive_statistics.percentiles[0],  // 11: the index of the fwd' 10% value
            flow.directional_info.negative_statistics.percentiles[0],  // 12: the index of the bwd' 10% value
            flow.statistics.percentiles[1],  // 13: the index of 20% value
            flow.directional_info.positive_statistics.percentiles[1],  // 14: the index of the fwd' 20% value
            flow.directional_info.negative_statistics.percentiles[1],  // 15: the index of the bwd' 20% value
            flow.statistics.percentiles[2],  // 16: the index of 30% value
            flow.directional_info.positive_statistics.percentiles[2],  // 17: the index of the fwd' 30% value
            flow.directional_info.negative_statistics.percentiles[2],  // 18: the index of the bwd' 30% value
            flow.statistics.percentiles[3],  // 19: the index of 40% value
            flow.directional_info.positive_statistics.percentiles[3],  // 20: the index of the fwd' 40% value
            flow.directional_info.negative_statistics.percentiles[3],  // 21: the index of the bwd' 40% value
            flow.statistics.percentiles[4],  // 22: the index of 50% value (median)
            flow.directional_info.positive_statistics.percentiles[4],  // 23: the index of the fwd' 50% value
            flow.directional_info.negative_statistics.percentiles[4],  // 24: the index of the bwd' 50% value
            flow.statistics.percentiles[5],  // 25: the index of 60% value
            flow.directional_info.positive_statistics.percentiles[5],  // 26: the index of the fwd' 60% value
            flow.directional_info.negative_statistics.percentiles[5],  // 27: the index of the bwd' 60% value
            flow.statistics.percentiles[6],  // 28: the index of 70% value
            flow.directional_info.positive_statistics.percentiles[6],  // 29: the index of the fwd' 70% value
            flow.directional_info.negative_statistics.percentiles[6],  // 30: the index of the bwd' 70% value
            flow.statistics.percentiles[7],  // 31: the index of 80% value
            flow.directional_info.positive_statistics.percentiles[7],  // 32: the index of the fwd' 80% value
            flow.directional_info.negative_statistics.percentiles[7],  // 33: the index of the bwd' 80% value
            flow.statistics.percentiles[8],  // 34: the index of 90% value
            flow.directional_info.positive_statistics.percentiles[8],  // 35: the index of the fwd' 90% value
            flow.directional_info.negative_statistics.percentiles[8],  // 36: the index of the bwd' 90% value
            static_cast<double>(flow.statistics.count),  // 37: total bidirection packets
            static_cast<double>(flow.protocol),  // 38: protocol
            flow.statistics.sum_intervals,  // 39: Flow duration
            static_cast<double>(flow.directional_info.positive_statistics.count),  // 40: total Fwd Packets
            static_cast<double>(flow.directional_info.negative_statistics.count),  // 41: total Bwd packets
            flow.directional_info.positive_statistics.sum_sizes,  // 42: total Length of Fwd Packet
            flow.directional_info.negative_statistics.sum_sizes,  // 43: total Length of Bwd Packet
            flow.statistics.min_value,  // 44: Min Packet Length
            flow.statistics.max_value,  // 45: Max Packet Length
            flow.statistics.mean,  // 46: Packet Length Mean
            flow.statistics.standard_deviation,  // 47: Packet Length Std
            flow.statistics.variance,  // 48: Packet Length Variance
            flow.directional_info.positive_statistics.min_value,  // 49: Fwd Packet Length Min
            flow.directional_info.positive_statistics.max_value,  // 50: Fwd Packet Length Max
            flow.directional_info.positive_statistics.mean,  // 51: Fwd Packet Length Mean
            flow.directional_info.positive_statistics.standard_deviation,  // 52: Fwd Packet Length Std
            flow.directional_info.negative_statistics.min_value,  // 53: Bwd Packet Length Min
            flow.directional_info.negative_statistics.max_value,  // 54: Bwd Packet Length Max
            flow.directional_info.negative_statistics.mean,  // 55: Bwd Packet Length Mean
            flow.directional_info.negative_statistics.standard_deviation,  // 56: Bwd Packet Length Std
            flow.statistics.flow_bytes_per_sec,  // 57: Flow Byte/s
            flow.statistics.flow_pkts_per_sec,  // 58: Flow Packets/s
            flow.directional_info.positive_statistics.flow_bytes_per_sec,  // 59: FWD Byte/s
            flow.directional_info.negative_statistics.flow_bytes_per_sec,  // 60: BWD Byte/s
            flow.directional_info.positive_statistics.flow_pkts_per_sec,  // 61: FWD Packets/s
            flow.directional_info.negative_statistics.flow_pkts_per_sec,  // 62: BWD Packets/s
            flow.statistics.iat_mean,  // 63: Flow IAT Mean
            flow.statistics.iat_max,  // 64: Flow IAT Max
            flow.statistics.iat_min,  // 65: Flow IAT Min
            flow.statistics.iat_std,  // 66: Flow IAT Std
            flow.directional_info.positive_statistics.iat_min,  // 67: Fwd IAT Min
            flow.directional_info.positive_statistics.iat_max,  // 68: Fwd IAT Max
            flow.directional_info.positive_statistics.iat_mean,  // 69: Fwd IAT Mean
            flow.directional_info.positive_statistics.iat_std,  // 70: Fwd IAT Std
            flow.directional_info.positive_statistics.sum_intervals,  // 71: Fwd IAT Total
            flow.directional_info.negative_statistics.iat_min,  // 72: Bwd IAT Min
            flow.directional_info.negative_statistics.iat_max,  // 73: Bwd IAT Max
            flow.directional_info.negative_statistics.iat_mean,  // 74: Bwd IAT Mean
            flow.directional_info.negative_statistics.iat_std,  // 75: Bwd IAT Std
            flow.directional_info.negative_statistics.sum_intervals,  // 76: Bwd IAT Total
            flow.down_up_ratio,  // 77: down/up Ratio
            flow.avg_subflows_pkts,  // 78: avg Subflow Packets
            flow.avg_subflows_bytes,  // 79: avg Subflow Bytes
            flow.avg_subflows_fwd_pkts,  // 80: avg Subflow Fwd Packets
            flow.avg_subflows_fwd_bytes,  // 81: avg Subflow Fwd Bytes
            flow.avg_subflows_bwd_pkts,  // 82: avg Subflow Bwd Packets
            flow.avg_subflows_bwd_bytes,  // 83: avg Subflow Bwd Bytes
            flow.idle_min,
            flow.idle_max,
            flow.idle_mean,
            flow.idle_std,
            flow.active_min,
            flow.active_max,
            flow.active_mean,
            flow.active_std
        };
        flow_samples.push_back(features);
        sizes_list.push_back(flow.sizes);
    }
    return std::make_pair(flow_samples, sizes_list);
}



namespace py = pybind11;

// Pybind11 接口
PYBIND11_MODULE(pcap_processor, m) {
    // py::class_<FlowKey>(m, "FlowKey")
    //     .def(py::init<>())
    //     .def_readwrite("src_ip", &FlowKey::src_ip)
    //     .def_readwrite("src_port", &FlowKey::src_port)
    //     .def_readwrite("dst_ip", &FlowKey::dst_ip)
    //     .def_readwrite("dst_port", &FlowKey::dst_port)
    //     .def_readwrite("protocol", &FlowKey::protocol);

    // py::class_<Statistics>(m, "Statistics")
    //     .def("print", &Statistics::print);

    // py::class_<DirectionalInfo>(m, "DirectionalInfo")
    //     .def(py::init<>())
    //     .def_readwrite("positive_start_time", &DirectionalInfo::positive_start_time)
    //     .def_readwrite("positive_intervals", &DirectionalInfo::positive_intervals)
    //     .def_readwrite("positive_sizes", &DirectionalInfo::positive_sizes)
    //     .def_readwrite("positive_statistics", &DirectionalInfo::positive_statistics)
    //     .def_readwrite("positive_wnd_sizes", &DirectionalInfo::positive_wnd_sizes)
    //     .def_readwrite("negative_start_time", &DirectionalInfo::negative_start_time)
    //     .def_readwrite("negative_intervals", &DirectionalInfo::negative_intervals)
    //     .def_readwrite("negative_sizes", &DirectionalInfo::negative_sizes)
    //     .def_readwrite("negative_statistics", &DirectionalInfo::negative_statistics)
    //     .def_readwrite("negative_wnd_sizes", &DirectionalInfo::negative_wnd_sizes)
    //     .def("print", &DirectionalInfo::print);

    // py::class_<SubFlow>(m, "SubFlow")
    //     .def(py::init<>())
    //     .def_readwrite("start_time", &SubFlow::start_time)
    //     .def_readwrite("intervals", &SubFlow::intervals)
    //     .def_readwrite("sizes", &SubFlow::sizes)
    //     .def_readwrite("wnd_sizes", &SubFlow::wnd_sizes)
    //     .def_readwrite("directional_info", &SubFlow::directional_info)
    //     .def_readwrite("statistics", &SubFlow::statistics)
    //     .def("print", &SubFlow::print);

    // py::class_<FlowInfo>(m, "FlowInfo")
    //     .def(py::init<>())
    //     .def_readwrite("start_time", &FlowInfo::start_time)
    //     .def_readwrite("intervals", &FlowInfo::intervals)
    //     .def_readwrite("sizes", &FlowInfo::sizes)
    //     .def_readwrite("protocol", &FlowInfo::protocol)
    //     .def_readwrite("wnd_sizes", &FlowInfo::wnd_sizes)
    //     .def_readwrite("directional_info", &FlowInfo::directional_info)
    //     .def_readwrite("statistics", &FlowInfo::statistics)
    //     .def_readwrite("current_flow", &FlowInfo::current_flow)
    //     .def_readwrite("sub_flows", &FlowInfo::sub_flows)
    //     .def("print", &FlowInfo::print);

    m.def("genarate_features_vector", &genarate_features_vector, "Process a pcap file and return feature vectors",
        py::arg("file_path"), py::arg("has_ethernet_header"));
}