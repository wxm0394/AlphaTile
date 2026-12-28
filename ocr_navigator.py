"""OCR-based zero-template semantic navigator for UI interaction.

Uses rapidocr_onnxruntime to detect Chinese text on screen and map to actions.
No template images required - purely text-based UI navigation.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional, Any
import numpy as np

# Default keyword-to-action mapping for common UI elements
DEFAULT_KEYWORD_MAP: Dict[str, str] = {
    "领取": "CLAIM",
    "再来一局": "REPLAY",
    "开始": "START",
    "确定": "CONFIRM",
    "签到": "SIGN_IN",
    "关闭": "CLOSE",
    "跳过": "SKIP",
    "继续": "CONTINUE",
    "返回": "BACK",
    "设置": "SETTINGS",
    "邮件": "MAIL",
    "任务": "TASK",
    "活动": "EVENT",
    "商店": "SHOP",
    "背包": "BAG",
    "好友": "FRIEND",
    "排行榜": "RANKING",
    "成就": "ACHIEVEMENT",
    "福利": "WELFARE",
    "每日": "DAILY",
    "周卡": "WEEKLY_CARD",
    "月卡": "MONTHLY_CARD",
    "充值": "RECHARGE",
    "购买": "BUY",
    "使用": "USE",
    "合成": "COMPOSE",
    "分解": "DECOMPOSE",
    "强化": "ENHANCE",
    "升级": "UPGRADE",
    "进阶": "ADVANCE",
    "觉醒": "AWAKEN",
    "装备": "EQUIP",
    "卸下": "UNEQUIP",
    "出售": "SELL",
    "锁定": "LOCK",
    "解锁": "UNLOCK",
    "一键": "ONE_CLICK",
    "全部": "ALL",
    "取消": "CANCEL",
    "拒绝": "REJECT",
    "接受": "ACCEPT",
    "同意": "AGREE",
    "不同意": "DISAGREE",
    "稍后": "LATER",
    "现在": "NOW",
    "立即": "IMMEDIATE",
    "免费": "FREE",
    "广告": "AD",
    "视频": "VIDEO",
    "双倍": "DOUBLE",
    "三倍": "TRIPLE",
    "加速": "SPEED_UP",
    "完成": "COMPLETE",
    "领取奖励": "CLAIM_REWARD",
    "查看": "VIEW",
    "详情": "DETAIL",
    "预览": "PREVIEW",
    "试玩": "TRIAL",
    "挑战": "CHALLENGE",
    "扫荡": "SWEEP",
    "自动": "AUTO",
    "手动": "MANUAL",
    "暂停": "PAUSE",
    "恢复": "RESUME",
    "重置": "RESET",
    "刷新": "REFRESH",
    "搜索": "SEARCH",
    "筛选": "FILTER",
    "排序": "SORT",
    "更多": "MORE",
    "收起": "COLLAPSE",
    "展开": "EXPAND",
    "上一页": "PREV_PAGE",
    "下一页": "NEXT_PAGE",
    "首页": "HOME",
    "个人": "PROFILE",
    "公告": "NOTICE",
    "帮助": "HELP",
    "客服": "SUPPORT",
    "反馈": "FEEDBACK",
    "关于": "ABOUT",
    "版本": "VERSION",
    "更新": "UPDATE",
    "下载": "DOWNLOAD",
    "安装": "INSTALL",
    "登录": "LOGIN",
    "注册": "REGISTER",
    "游客": "GUEST",
    "账号": "ACCOUNT",
    "密码": "PASSWORD",
    "验证码": "VERIFY_CODE",
    "绑定": "BIND",
    "解绑": "UNBIND",
    "修改": "MODIFY",
    "找回": "RECOVER",
    "退出": "LOGOUT",
    "切换": "SWITCH",
    "服务器": "SERVER",
    "区服": "ZONE",
    "角色": "CHARACTER",
    "创建": "CREATE",
    "删除": "DELETE",
    "进入": "ENTER",
    "匹配": "MATCH",
    "组队": "TEAM",
    "邀请": "INVITE",
    "申请": "APPLY",
    "踢出": "KICK",
    "离开": "LEAVE",
    "解散": "DISBAND",
    "准备": "READY",
    "取消准备": "UNREADY",
    "开始游戏": "START_GAME",
    "结束": "END",
    "结算": "SETTLEMENT",
    "胜利": "VICTORY",
    "失败": "DEFEAT",
    "平局": "DRAW",
    "积分": "SCORE",
    "经验": "EXP",
    "金币": "GOLD",
    "钻石": "DIAMOND",
    "体力": "ENERGY",
    "耐力": "STAMINA",
    "行动力": "AP",
    "CD": "COOLDOWN",
    "冷却": "COOLDOWN",
    "倒计时": "COUNTDOWN",
    "剩余": "REMAINING",
    "已满": "FULL",
    "不足": "INSUFFICIENT",
    "上限": "MAX",
    "下限": "MIN",
}


class OCRNavigator:
    """OCR-based UI navigator using rapidocr_onnxruntime."""

    def __init__(
        self,
        keyword_map: Optional[Dict[str, str]] = None,
        det_model_path: Optional[str] = None,
        rec_model_path: Optional[str] = None,
        cls_model_path: Optional[str] = None,
        use_angle_cls: bool = True,
        det_db_thresh: float = 0.3,
        det_db_box_thresh: float = 0.5,
        det_db_unclip_ratio: float = 1.6,
        rec_batch_num: int = 6,
        max_text_length: int = 25,
        use_gpu: bool = False,
        gpu_id: int = 0,
    ):
        """
        Initialize OCR navigator.

        Args:
            keyword_map: Mapping from Chinese keywords to action types.
                        Defaults to DEFAULT_KEYWORD_MAP.
            det_model_path: Path to detection model (.onnx)
            rec_model_path: Path to recognition model (.onnx)
            cls_model_path: Path to classification model (.onnx)
            use_angle_cls: Whether to use angle classifier
            det_db_thresh: Detection threshold
            det_db_box_thresh: Box threshold
            det_db_unclip_ratio: Unclip ratio
            rec_batch_num: Recognition batch size
            max_text_length: Max text length
            use_gpu: Whether to use GPU
            gpu_id: GPU device ID
        """
        self.keyword_map = keyword_map or DEFAULT_KEYWORD_MAP
        self._ocr = None
        self._init_params = {
            'det_model_path': det_model_path,
            'rec_model_path': rec_model_path,
            'cls_model_path': cls_model_path,
            'use_angle_cls': use_angle_cls,
            'det_db_thresh': det_db_thresh,
            'det_db_box_thresh': det_db_box_thresh,
            'det_db_unclip_ratio': det_db_unclip_ratio,
            'rec_batch_num': rec_batch_num,
            'max_text_length': max_text_length,
            'use_gpu': use_gpu,
            'gpu_id': gpu_id,
        }

    def _lazy_init(self):
        """Lazy initialization of OCR engine."""
        if self._ocr is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self._ocr = RapidOCR(**{k: v for k, v in self._init_params.items() if v is not None})
            except ImportError:
                raise RuntimeError(
                    "rapidocr_onnxruntime not installed. "
                    "Install with: pip install rapidocr-onnxruntime"
                )

    def find_text_and_click(
        self,
        frame: np.ndarray,
        keyword_map: Optional[Dict[str, str]] = None,
        conf_threshold: float = 0.7,
    ) -> Optional[Tuple[str, Tuple[int, int]]]:
        """
        Find text in frame matching keywords and return action + click coordinates.

        Args:
            frame: Input image as numpy array (H, W, 3) BGR or RGB
            keyword_map: Optional override for keyword mapping
            conf_threshold: Minimum OCR confidence to accept

        Returns:
            Tuple of (action_type, (cx, cy)) or None if no match
        """
        self._lazy_init()

        # Run OCR
        result, _ = self._ocr(frame)
        if result is None:
            return None

        # result format: list of (box, text, confidence)
        # box: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] - 4 corners
        kmap = keyword_map or self.keyword_map

        best_match: Optional[Tuple[str, Tuple[int, int], float]] = None

        for box, text, conf in result:
            if conf < conf_threshold:
                continue

            # Check if any keyword is contained in the recognized text
            for keyword, action in kmap.items():
                if keyword in text:
                    # Calculate center of bounding box
                    box_arr = np.array(box, dtype=np.float32)
                    cx = int(box_arr[:, 0].mean())
                    cy = int(box_arr[:, 1].mean())

                    if best_match is None or conf > best_match[2]:
                        best_match = (action, (cx, cy), conf)

        if best_match:
            return best_match[0], best_match[1]
        return None

    def find_all_text(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.5,
    ) -> List[Dict[str, Any]]:
        """
        Find all text in frame with positions and confidence.

        Returns:
            List of dicts with keys: 'text', 'confidence', 'box', 'center'
        """
        self._lazy_init()

        result, _ = self._ocr(frame)
        if result is None:
            return []

        output = []
        for box, text, conf in result:
            if conf < conf_threshold:
                continue
            box_arr = np.array(box, dtype=np.float32)
            cx = int(box_arr[:, 0].mean())
            cy = int(box_arr[:, 1].mean())
            output.append({
                'text': text,
                'confidence': float(conf),
                'box': box,
                'center': (cx, cy),
            })
        return output

    def find_keyword_positions(
        self,
        frame: np.ndarray,
        keywords: List[str],
        conf_threshold: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """
        Find positions of specific keywords in frame.

        Returns:
            List of dicts with keys: 'keyword', 'action', 'text', 'confidence', 'center'
        """
        self._lazy_init()

        result, _ = self._ocr(frame)
        if result is None:
            return []

        output = []
        for box, text, conf in result:
            if conf < conf_threshold:
                continue
            for keyword in keywords:
                if keyword in text:
                    action = self.keyword_map.get(keyword, "UNKNOWN")
                    box_arr = np.array(box, dtype=np.float32)
                    cx = int(box_arr[:, 0].mean())
                    cy = int(box_arr[:, 1].mean())
                    output.append({
                        'keyword': keyword,
                        'action': action,
                        'text': text,
                        'confidence': float(conf),
                        'center': (cx, cy),
                    })
        return output


def create_ocr_navigator(
    keyword_map: Optional[Dict[str, str]] = None,
    **kwargs
) -> OCRNavigator:
    """Factory function to create OCRNavigator with custom settings."""
    return OCRNavigator(keyword_map=keyword_map, **kwargs)


if __name__ == "__main__":
    # Demo: show how to use (requires rapidocr_onnxruntime installed)
    print("OCR Navigator module loaded.")
    print(f"Default keyword map has {len(DEFAULT_KEYWORD_MAP)} entries.")
    print("Usage:")
    print("  from ocr_navigator import OCRNavigator")
    print("  nav = OCRNavigator()")
    print("  result = nav.find_text_and_click(frame)")
    print("  if result:")
    print("      action, (cx, cy) = result")
    print("      # click at (cx, cy)")