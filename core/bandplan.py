# -*- coding: utf-8 -*-
"""China Mainland + ITU Band Plan definitions for spectrum overlay (inspired by SDR++ china.json)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BandEntry:
    start_mhz: float
    end_mhz: float
    name: str
    category: str  # amateur | broadcast | aviation | satellite | marine | pmr | ism | mobile


# Category RGBA colors for top spectrum ribbon (subtle, low-noise macOS dark tints)
CATEGORY_COLORS = {
    "amateur":   (150, 110, 235, 48),
    "broadcast": (48, 209, 88, 44),
    "aviation":  (10, 132, 255, 48),
    "satellite": (255, 214, 10, 44),
    "marine":    (90, 200, 250, 46),
    "pmr":       (255, 159, 10, 44),
    "ism":       (255, 69, 58, 44),
    "mobile":    (142, 142, 147, 36),
}

CATEGORY_BORDER = {
    "amateur":   (180, 150, 250, 110),
    "broadcast": (86, 211, 118, 110),
    "aviation":  (90, 180, 255, 110),
    "satellite": (255, 220, 88, 110),
    "marine":    (120, 215, 255, 110),
    "pmr":       (255, 178, 72, 110),
    "ism":       (255, 115, 105, 110),
    "mobile":    (160, 165, 175, 90),
}

# Comprehensive China Mainland VHF / UHF / L-Band allocation table (24 - 1764 MHz)
CHINA_BANDPLAN: list[BandEntry] = [
    BandEntry(24.890, 24.990, "12m 业余波段", "amateur"),
    BandEntry(25.670, 26.100, "短波广播", "broadcast"),
    BandEntry(26.965, 27.405, "CB 民用波段", "pmr"),
    BandEntry(28.000, 29.700, "10m 业余波段", "amateur"),
    BandEntry(50.000, 54.000, "6m 业余波段", "amateur"),
    BandEntry(76.000, 87.000, "校园广播 / VHF电视", "broadcast"),
    BandEntry(87.000, 108.000, "FM 调频广播 (WFM)", "broadcast"),
    BandEntry(108.000, 117.975, "航空导航 (VOR/ILS)", "aviation"),
    BandEntry(117.975, 137.000, "民航陆空通话 (AM)", "aviation"),
    BandEntry(137.000, 138.000, "气象卫星下行 (NOAA/Meteor)", "satellite"),
    BandEntry(138.000, 144.000, "VHF 专网 / 对讲", "pmr"),
    BandEntry(144.000, 144.150, "2m 业余 CW 弱信号", "amateur"),
    BandEntry(144.150, 148.000, "2m 业余无线电 (VHF)", "amateur"),
    BandEntry(148.000, 156.000, "VHF 行业专网 / 铁路", "pmr"),
    BandEntry(156.000, 161.950, "海事 VHF 通信", "marine"),
    BandEntry(161.950, 162.050, "AIS 船舶识别", "marine"),
    BandEntry(162.050, 174.000, "VHF 行业专网", "pmr"),
    BandEntry(174.000, 223.000, "数字电视 / DAB 广播", "broadcast"),
    BandEntry(223.000, 235.000, "数传 / 行业遥测", "pmr"),
    BandEntry(314.500, 315.500, "315MHz 遥控 ISM", "ism"),
    BandEntry(350.000, 390.000, "350M 专用集群", "pmr"),
    BandEntry(400.000, 406.000, "气象探空气球 / 专网", "satellite"),
    BandEntry(406.000, 406.100, "国际搜救卫星 EPIRB", "satellite"),
    BandEntry(406.100, 409.750, "UHF 行业对讲 / 专网", "pmr"),
    BandEntry(409.750, 409.988, "公众免执照对讲 (20ch)", "pmr"),
    BandEntry(409.988, 430.000, "UHF 专网 / 集群对讲", "pmr"),
    BandEntry(430.000, 432.000, "70cm 业余弱信号 / CW", "amateur"),
    BandEntry(432.000, 433.050, "70cm 业余直频 / 上行", "amateur"),
    BandEntry(433.050, 434.790, "70cm 业余 & 433 ISM 微功率", "ism"),
    BandEntry(434.790, 435.000, "70cm 业余直频 / 上行", "amateur"),
    BandEntry(435.000, 438.000, "70cm 业余卫星业务", "satellite"),
    BandEntry(438.000, 440.000, "70cm 业余中继下行 (NFM/DMR)", "amateur"),
    BandEntry(440.000, 470.000, "UHF 商业/专网对讲", "pmr"),
    BandEntry(470.000, 702.000, "地面数字电视 DTMB", "broadcast"),
    BandEntry(703.000, 803.000, "5G 700MHz 移动通信", "mobile"),
    BandEntry(825.000, 960.000, "移动通信 4G/5G & 915 ISM", "mobile"),
    BandEntry(1088.000, 1092.000, "ADS-B 航空二次雷达", "aviation"),
    BandEntry(1240.000, 1300.000, "23cm 业余波段", "amateur"),
    BandEntry(1565.000, 1585.000, "GPS / 北斗 L1 卫星导航", "satellite"),
]


def query_visible_bands(f_min_mhz: float, f_max_mhz: float) -> list[BandEntry]:
    return [b for b in CHINA_BANDPLAN if b.end_mhz > f_min_mhz and b.start_mhz < f_max_mhz]


def describe_freq_band(freq_mhz: float) -> str:
    for b in CHINA_BANDPLAN:
        if b.start_mhz <= freq_mhz <= b.end_mhz:
            return b.name
    return "未划分 / 其他业务"
