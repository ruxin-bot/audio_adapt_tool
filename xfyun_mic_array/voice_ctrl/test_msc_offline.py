#!/usr/bin/env python3
"""MSC 离线语法识别测试脚本 v2
设置正确的 ctypes 函数签名，用已有 PCM 测试文件验证
"""
import ctypes
import os
import sys
import time

LIB_DIR = "/home/rain/Offline_code/libs/arm64"
WORK_DIR = "/home/rain/Offline_code/bin/msc"

# MSC 常量
MSP_AUDIO_SAMPLE_FIRST = 0
MSP_AUDIO_SAMPLE_CONTINUE = 1
MSP_AUDIO_SAMPLE_LAST = 2
MSP_EP_AFTER_SPEECH = 3
MSP_REC_STATUS_COMPLETE = 5

ERR_MAP = {
    0: "SUCCESS", 10102: "FILE_NOT_FOUND", 10106: "INVALID_PARA",
    10110: "NO_LICENSE", 10114: "TIME_OUT", 11212: "UNKNOWN_11212",
}

def err_name(code):
    return ERR_MAP.get(code, f"UNKNOWN({code})")


def main():
    os.chdir(WORK_DIR)
    print(f"工作目录: {os.getcwd()}")

    lib = ctypes.CDLL(os.path.join(LIB_DIR, "libmsc.so"))
    print("libmsc.so 加载成功")

    # 设置函数签名 — 关键!
    lib.MSPLogin.restype = ctypes.c_int
    lib.MSPLogin.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]

    lib.MSPLogout.restype = ctypes.c_int
    lib.MSPLogout.argtypes = []

    lib.QISRSessionBegin.restype = ctypes.c_char_p  # 返回 const char*
    lib.QISRSessionBegin.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]

    lib.QISRAudioWrite.restype = ctypes.c_int
    lib.QISRAudioWrite.argtypes = [
        ctypes.c_char_p,       # sessionID
        ctypes.c_void_p,       # waveData
        ctypes.c_uint,         # waveLen
        ctypes.c_int,          # audioStatus
        ctypes.POINTER(ctypes.c_int),  # epStatus
        ctypes.POINTER(ctypes.c_int),  # recogStatus
    ]

    lib.QISRGetResult.restype = ctypes.c_char_p  # 返回 const char*
    lib.QISRGetResult.argtypes = [
        ctypes.c_char_p,       # sessionID
        ctypes.POINTER(ctypes.c_int),  # rsltStatus
        ctypes.c_int,          # waitTime
        ctypes.POINTER(ctypes.c_int),  # errorCode
    ]

    lib.QISRSessionEnd.restype = ctypes.c_int
    lib.QISRSessionEnd.argtypes = [ctypes.c_char_p, ctypes.c_char_p]

    # 1. MSPLogin
    ret = lib.MSPLogin(None, None, b"appid = e42666b8")
    print(f"MSPLogin: {ret} ({err_name(ret)})")
    if ret != 0:
        return 1

    try:
        # 2. QISRSessionBegin — 第一个参数传 NULL (离线语法通过 local_grammar 参数指定)
        session_params = (
            b"engine_type = local, "
            b"asr_res_path = fo|res/asr/common.jet, "
            b"sample_rate = 16000, "
            b"grm_build_path = res/asr/GrmBuilld, "
            b"local_grammar = call, "
            b"result_type = plain, "
            b"result_encoding = UTF-8"
        )
        err_code = ctypes.c_int(0)
        session_id = lib.QISRSessionBegin(None, session_params, ctypes.byref(err_code))
        print(f"QISRSessionBegin: err={err_code.value} ({err_name(err_code.value)})")
        if err_code.value != 0 or not session_id:
            print("会话创建失败!")
            return 1
        print(f"session_id = {session_id}")

        # 3. 读取测试 PCM
        pcm_file = "/home/rain/Offline_code/bin/wav/ddhgdw.pcm"
        with open(pcm_file, "rb") as f:
            pcm_data = f.read()
        print(f"PCM 文件: {len(pcm_data)} 字节")

        # 4. QISRAudioWrite — 分帧送入
        FRAME_LEN = 640  # 20ms @ 16kHz/16bit/mono
        offset = 0
        audio_status = MSP_AUDIO_SAMPLE_FIRST
        ep_status = ctypes.c_int(0)
        rec_status = ctypes.c_int(0)
        frame_count = 0
        first_err = None

        print("送入音频...")
        while offset < len(pcm_data):
            chunk = pcm_data[offset:offset + FRAME_LEN]
            chunk_len = len(chunk)

            if offset + FRAME_LEN >= len(pcm_data):
                audio_status = MSP_AUDIO_SAMPLE_LAST

            # 将 Python bytes 转为 ctypes 缓冲区
            buf = (ctypes.c_char * chunk_len)(*chunk)

            ret = lib.QISRAudioWrite(
                session_id,
                buf,
                chunk_len,
                audio_status,
                ctypes.byref(ep_status),
                ctypes.byref(rec_status),
            )

            if ret != 0:
                first_err = ret
                print(f"  帧#{frame_count} 失败: ret={ret} ({err_name(ret)}) ep={ep_status.value} rec={rec_status.value}")
                # 第一次失败后停止
                break

            frame_count += 1
            if audio_status == MSP_AUDIO_SAMPLE_FIRST:
                audio_status = MSP_AUDIO_SAMPLE_CONTINUE

            if frame_count % 50 == 0:
                print(f"  帧 {frame_count}, ep={ep_status.value}, rec={rec_status.value}")

            if ep_status.value == MSP_EP_AFTER_SPEECH:
                print(f"  EP_AFTER_SPEECH @帧{frame_count}")
                break

            offset += FRAME_LEN

        if first_err is None:
            print(f"音频送入完成: {frame_count} 帧")

            # 5. QISRGetResult
            print("获取识别结果...")
            rslt_status = ctypes.c_int(0)
            result_text = ""
            for i in range(50):
                err = ctypes.c_int(0)
                result = lib.QISRGetResult(session_id, ctypes.byref(rslt_status), 0, ctypes.byref(err))
                if err.value != 0:
                    print(f"  QISRGetResult 错误: {err.value} ({err_name(err.value)})")
                    break
                if result:
                    result_text += result.decode("utf-8", errors="replace")
                if rslt_status.value == MSP_REC_STATUS_COMPLETE:
                    break
                time.sleep(0.1)

            print(f"\n=== 识别结果: [{result_text}] ===")
            print(f"rslt_status={rslt_status.value}")
        else:
            print(f"\nQISRAudioWrite 失败，无法获取结果")
            # 尝试不同的参数组合
            print("\n--- 尝试 result_type=xml ---")
            lib.QISRSessionEnd(session_id, b"err")

            session_params_xml = (
                b"engine_type = local, "
                b"asr_res_path = fo|res/asr/common.jet, "
                b"sample_rate = 16000, "
                b"grm_build_path = res/asr/GrmBuilld, "
                b"local_grammar = call, "
                b"result_type = xml, "
                b"result_encoding = UTF-8"
            )
            err_code2 = ctypes.c_int(0)
            session_id2 = lib.QISRSessionBegin(None, session_params_xml, ctypes.byref(err_code2))
            print(f"QISRSessionBegin(xml): err={err_code2.value}")
            if err_code2.value == 0 and session_id2:
                ep2 = ctypes.c_int(0)
                rec2 = ctypes.c_int(0)
                buf2 = (ctypes.c_char * min(FRAME_LEN, len(pcm_data)))(*pcm_data[:FRAME_LEN])
                ret2 = lib.QISRAudioWrite(session_id2, buf2, FRAME_LEN, MSP_AUDIO_SAMPLE_FIRST,
                                         ctypes.byref(ep2), ctypes.byref(rec2))
                print(f"QISRAudioWrite(xml, first frame): ret={ret2} ({err_name(ret2)})")
                lib.QISRSessionEnd(session_id2, b"test")

        # 6. Cleanup
        if first_err is None:
            lib.QISRSessionEnd(session_id, b"test done")

    finally:
        ret = lib.MSPLogout()
        print(f"MSPLogout: {ret}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
