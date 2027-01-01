#include "psp_hle/nid_table.hpp"
#include "psp_gfx/gfx_backend.hpp"
#include "psp_hle/ge_hle.hpp"
#include "psp_hle/kernel_hle.hpp"
#include "psp_hle/utility_hle.hpp"
#include "mpeg_hle.hpp"

#include <cstdio>
#include <cstring>

namespace psp_hle {

namespace {

// Minimal M1 HLE handlers for core kernel / sysmem / GE query / utility NIDs.
void hle_return_zero(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 0u;
}

void hle_sceKernelGetThreadId(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 1u;
}

void hle_sceKernelGetModuleId(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 1u;
}

void hle_sceKernelMaxFreeMemSize(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 20u * 1024u * 1024u;
}

void hle_sceKernelTotalFreeMemSize(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 20u * 1024u * 1024u;
}

void hle_sceGeEdramGetAddr(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = GuestMemory::EDRAM_BASE;
}

void hle_sceGeEdramGetSize(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = GuestMemory::EDRAM_SIZE;
}

void hle_sceRtcGetTickResolution(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = 1000000u;
}

void hle_sceDisplayGetFramePerSec(CpuContext& ctx, GuestMemory& /*mem*/) {
    // 59.94f in $f0
    ctx.fpr[0] = 59.94005994f;
    ctx.gpr[2] = 0u;
}

void hle_sceKernelExitGame(CpuContext& ctx, GuestMemory& /*mem*/) {
    std::fprintf(stderr, "[HALT] reason=sceKernelExitGame pc=0x%08X ra=0x%08X target=0x0\n",
                 ctx.pc, ctx.gpr[31]);
    ctx.halted = true;
    ctx.gpr[2] = 0u;
}

uint32_t g_cpu_intr_enabled = 1u;

void hle_sceKernelCpuSuspendIntr(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = g_cpu_intr_enabled;
    g_cpu_intr_enabled = 0u;
}

void hle_sceKernelCpuResumeIntr(CpuContext& ctx, GuestMemory& /*mem*/) {
    g_cpu_intr_enabled = (ctx.gpr[4] != 0u) ? 1u : 0u;
    ctx.gpr[2] = 0u;
}

void hle_sceKernelIsCpuIntrEnable(CpuContext& ctx, GuestMemory& /*mem*/) {
    ctx.gpr[2] = g_cpu_intr_enabled;
}

void hle_sceDmacMemcpy(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t dst  = ctx.gpr[4];
    const uint32_t src  = ctx.gpr[5];
    const uint32_t size = ctx.gpr[6];
    if (size > 0u && mem.is_valid(dst, size) && mem.is_valid(src, size)) {
        std::memmove(mem.ptr(dst), mem.ptr(src), size);
        mpeg_notice_copy(mem, dst, src, size);
    }
    ctx.gpr[2] = 0u;
}

void hle_sceUtilityGetSystemParamInt(CpuContext& ctx, GuestMemory& mem) {
    const int32_t  id   = static_cast<int32_t>(ctx.gpr[4]);
    const uint32_t pval = ctx.gpr[5];
    int32_t val = 0;
    if (id == 8) val = 1;       // PSP_SYSTEMPARAM_ID_INT_LANGUAGE = ENGLISH
    else if (id == 9) val = 1;  // PSP_SYSTEMPARAM_ID_INT_UNKNOWN / button assign = X
    else if (id == 1) val = 1;  // TIME_FORMAT = 24H
    else if (id == 2) val = 0;  // DATE_FORMAT = YYYYMMDD
    if (pval != 0u && mem.is_valid(pval, 4)) {
        mem.write32(pval, static_cast<uint32_t>(val));
    }
    ctx.gpr[2] = 0u;
}

void hle_sceUtilityGetSystemParamString(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t pstr = ctx.gpr[5];
    const uint32_t len  = ctx.gpr[6];
    if (pstr != 0u && len > 0u && mem.is_valid(pstr, len)) {
        static constexpr char kNick[] = "PSP";
        const size_t copy_len = (len - 1u < 3u) ? (len - 1u) : 3u;
        std::memcpy(mem.ptr(pstr), kNick, copy_len);
        mem.write8(pstr + static_cast<uint32_t>(copy_len), 0u);
    }
    ctx.gpr[2] = 0u;
}

} // namespace

const std::vector<NidEntry>& NidTable::known_entries() {
    static const std::vector<NidEntry> kEntries = {
        {0x46ebb729u, "sceUmdUser", "sceUmdCheckMedium"},
        {0x56202973u, "sceUmdUser", "sceUmdWaitDriveStatWithTimer"},
        {0xaee7404du, "sceUmdUser", "sceUmdRegisterUMDCallBack"},
        {0xc6183d47u, "sceUmdUser", "sceUmdActivate"},
        {0xe83742bau, "sceUmdUser", "sceUmdDeactivate"},
        {0x136caf51u, "sceAudio", "sceAudioOutputBlocking"},
        {0x13f592bcu, "sceAudio", "sceAudioOutputPannedBlocking"},
        {0x5ec81c55u, "sceAudio", "sceAudioChReserve"},
        {0x6fc46853u, "sceAudio", "sceAudioChRelease"},
        {0x95fd0c2du, "sceAudio", "sceAudioChangeChannelConfig"},
        {0xb011922fu, "sceAudio", "sceAudioGetChannelRestLength"},
        {0xb7e1d8e7u, "sceAudio", "sceAudioChangeChannelVolume"},
        {0xcb2e439eu, "sceAudio", "sceAudioSetChannelDataLen"},
        {0xe2d56b2du, "sceAudio", "sceAudioOutputPanned"},
        {0x6d4bec68u, "sceAudio", "sceAudioInput"},
        {0x87b2e651u, "sceAudio", "sceAudioWaitInputEnd"},
        {0xe926d3fbu, "sceAudio", "sceAudioInputInitEx"},
        {0x019b25ebu, "sceSasCore", "__sceSasSetADSR"},
        {0x267a6dd2u, "sceSasCore", "__sceSasRevParam"},
        {0x2c8e6ab3u, "sceSasCore", "__sceSasGetPauseFlag"},
        {0x33d4ab37u, "sceSasCore", "__sceSasRevType"},
        {0x42778a9fu, "sceSasCore", "__sceSasInit"},
        {0x440ca7d8u, "sceSasCore", "__sceSasSetVolume"},
        {0x50a14dfcu, "sceSasCore", "__sceSasCoreWithMix"},
        {0x5f9529f6u, "sceSasCore", "__sceSasSetSL"},
        {0x68a46b95u, "sceSasCore", "__sceSasGetEndFlag"},
        {0x74ae582au, "sceSasCore", "__sceSasGetEnvelopeHeight"},
        {0x76f01acau, "sceSasCore", "__sceSasSetKeyOn"},
        {0x787d04d5u, "sceSasCore", "__sceSasSetPause"},
        {0x99944089u, "sceSasCore", "__sceSasSetVoice"},
        {0x9ec3676au, "sceSasCore", "__sceSasSetADSRmode"},
        {0xa0cf2fa4u, "sceSasCore", "__sceSasSetKeyOff"},
        {0xa3589d81u, "sceSasCore", "__sceSasCore"},
        {0xad84d37fu, "sceSasCore", "__sceSasSetPitch"},
        {0xb7660a23u, "sceSasCore", "__sceSasSetNoise"},
        {0xcbcd4f79u, "sceSasCore", "__sceSasSetSimpleADSR"},
        {0xd5a229c9u, "sceSasCore", "__sceSasRevEVOL"},
        {0xf983b186u, "sceSasCore", "__sceSasRevVON"},
        {0x0e3c2e9du, "sceMpeg", "sceMpegAvcDecode"},
        {0x13407f13u, "sceMpeg", "sceMpegRingbufferDestruct"},
        {0x167afd9eu, "sceMpeg", "sceMpegInitAu"},
        {0x21ff80e4u, "sceMpeg", "sceMpegQueryStreamOffset"},
        {0x37295ed8u, "sceMpeg", "sceMpegRingbufferConstruct"},
        {0x42560f23u, "sceMpeg", "sceMpegRegistStream"},
        {0x591a4aa2u, "sceMpeg", "sceMpegUnRegistStream"},
        {0x606a4649u, "sceMpeg", "sceMpegDelete"},
        {0x611e9e11u, "sceMpeg", "sceMpegQueryStreamSize"},
        {0x682a619bu, "sceMpeg", "sceMpegInit"},
        {0x707b7629u, "sceMpeg", "sceMpegFlushAllStream"},
        {0x740fccd1u, "sceMpeg", "sceMpegAvcDecodeStop"},
        {0x800c44dfu, "sceMpeg", "sceMpegAtracDecode"},
        {0x874624d6u, "sceMpeg", "sceMpegFinish"},
        {0xa780cf7eu, "sceMpeg", "sceMpegMallocAvcEsBuf"},
        {0xb240a59eu, "sceMpeg", "sceMpegRingbufferPut"},
        {0xb5f6dc87u, "sceMpeg", "sceMpegRingbufferAvailableSize"},
        {0xc132e22fu, "sceMpeg", "sceMpegQueryMemSize"},
        {0xceb870b1u, "sceMpeg", "sceMpegFreeAvcEsBuf"},
        {0xd7a29f46u, "sceMpeg", "sceMpegRingbufferQueryMemSize"},
        {0xd8c5f121u, "sceMpeg", "sceMpegCreate"},
        {0xe1ce83a7u, "sceMpeg", "sceMpegGetAtracAu"},
        {0xf8dcb679u, "sceMpeg", "sceMpegQueryAtracEsSize"},
        {0xfe246728u, "sceMpeg", "sceMpegGetAvcAu"},
        {0x617f3fe6u, "sceDmac", "sceDmacMemcpy"},
        {0xe7c27d1bu, "sceRtc", "sceRtcGetCurrentClockLocalTime"},
        {0x3f7ad767u, "sceRtc", "sceRtcGetCurrentTick"},
        {0xc41c2853u, "sceRtc", "sceRtcGetTickResolution"},
        {0x1579a159u, "sceUtility", "sceUtilityLoadNetModule"},
        {0x2ad8e239u, "sceUtility", "sceUtilityMsgDialogInitStart"},
        {0x34b78343u, "sceUtility", "sceUtilityGetSystemParamString"},
        {0x3dfaeba9u, "sceUtility", "sceUtilityOskShutdownStart"},
        {0x4928bd96u, "sceUtility", "sceUtilityMsgDialogAbort"},
        {0x4b85c861u, "sceUtility", "sceUtilityOskUpdate"},
        {0x4db1e739u, "sceUtility", "sceUtilityNetconfInitStart"},
        {0x50c4cd57u, "sceUtility", "sceUtilitySavedataInitStart"},
        {0x6332aa39u, "sceUtility", "sceUtilityNetconfGetStatus"},
        {0x64d50c56u, "sceUtility", "sceUtilityUnloadNetModule"},
        {0x67af3428u, "sceUtility", "sceUtilityMsgDialogShutdownStart"},
        {0x7853182du, "sceUtility", "sceUtilityGameSharingUpdate"},
        {0x8874dbe0u, "sceUtility", "sceUtilitySavedataGetStatus"},
        {0x91e70e35u, "sceUtility", "sceUtilityNetconfUpdate"},
        {0x946963f3u, "sceUtility", "sceUtilityGameSharingGetStatus"},
        {0x95fc253bu, "sceUtility", "sceUtilityMsgDialogUpdate"},
        {0x9790b33cu, "sceUtility", "sceUtilitySavedataShutdownStart"},
        {0x9a1c91d7u, "sceUtility", "sceUtilityMsgDialogGetStatus"},
        {0xa5da2406u, "sceUtility", "sceUtilityGetSystemParamInt"},
        {0xc492f751u, "sceUtility", "sceUtilityGameSharingInitStart"},
        {0xd4b95ffbu, "sceUtility", "sceUtilitySavedataUpdate"},
        {0xefc6f80fu, "sceUtility", "sceUtilityGameSharingShutdownStart"},
        {0xf3f76017u, "sceUtility", "sceUtilityOskGetStatus"},
        {0xf6269b82u, "sceUtility", "sceUtilityOskInitStart"},
        {0xf88155f6u, "sceUtility", "sceUtilityNetconfShutdownStart"},
        {0xd7763699u, "sceWlanDrv", "sceWlanGetSwitchState"},
        {0x0bf0a3aeu, "sceNet", "sceNetGetLocalEtherAddr"},
        {0x281928a9u, "sceNet", "sceNetTerm"},
        {0x39af39a6u, "sceNet", "sceNetInit"},
        {0x89360950u, "sceNet", "sceNetEtherNtostr"},
        {0xa62c6f57u, "sceNetAdhoc", "sceNetAdhocTerm"},
        {0xe1d621d7u, "sceNetAdhoc", "sceNetAdhocInit"},
        {0x6f92741bu, "sceNetAdhoc", "sceNetAdhocPdpCreate"},
        {0x7f27bb5eu, "sceNetAdhoc", "sceNetAdhocPdpDelete"},
        {0xabed3790u, "sceNetAdhoc", "sceNetAdhocPdpSend"},
        {0xc7c1fc57u, "sceNetAdhoc", "sceNetAdhocGetPdpStat"},
        {0xdfe53e03u, "sceNetAdhoc", "sceNetAdhocPdpRecv"},
        {0x20b317a0u, "sceNetAdhocctl", "sceNetAdhocctlAddHandler"},
        {0x34401d65u, "sceNetAdhocctl", "sceNetAdhocctlDisconnect"},
        {0x6402490bu, "sceNetAdhocctl", "sceNetAdhocctlDelHandler"},
        {0x75ecd386u, "sceNetAdhocctl", "sceNetAdhocctlGetState"},
        {0x9d689e13u, "sceNetAdhocctl", "sceNetAdhocctlTerm"},
        {0xded9d28eu, "sceNetAdhocctl", "sceNetAdhocctlGetParameter"},
        {0xe26f226eu, "sceNetAdhocctl", "sceNetAdhocctlInit"},
        {0x17943399u, "sceNetInet", "sceNetInetInit"},
        {0xa9ed66b9u, "sceNetInet", "sceNetInetTerm"},
        {0x05038fc7u, "sceNetInet", "sceNetInetSendto"},
        {0x162e6fd5u, "sceNetInet", "sceNetInetGetsockname"},
        {0x1a33f9aeu, "sceNetInet", "sceNetInetBind"},
        {0x1bdf5d13u, "sceNetInet", "sceNetInetInetAton"},
        {0x2fe71fe7u, "sceNetInet", "sceNetInetSetsockopt"},
        {0x410b34aau, "sceNetInet", "sceNetInetConnect"},
        {0x4a114c7cu, "sceNetInet", "sceNetInetGetsockopt"},
        {0x4cfe4e56u, "sceNetInet", "sceNetInetShutdown"},
        {0x5be8d595u, "sceNetInet", "sceNetInetSelect"},
        {0x774e36f4u, "sceNetInet", "sceNetInetSendmsg"},
        {0x7aa671bcu, "sceNetInet", "sceNetInetSend"},
        {0x8b7b220fu, "sceNetInet", "sceNetInetSocket"},
        {0x8d7284eau, "sceNetInet", "sceNetInetClose"},
        {0xb75d5b0au, "sceNetInet", "sceNetInetInetAddr"},
        {0xc91142e4u, "sceNetInet", "sceNetInetRecvfrom"},
        {0xcda85c99u, "sceNetInet", "sceNetInetRecv"},
        {0xd10a1a7au, "sceNetInet", "sceNetInetListen"},
        {0xdb094e1bu, "sceNetInet", "sceNetInetAccept"},
        {0xfaabb1ddu, "sceNetInet", "sceNetInetPoll"},
        {0xfbabe411u, "sceNetInet", "sceNetInetGetErrno"},
        {0x5deac81bu, "sceNetApctl", "sceNetApctlGetState"},
        {0xb3edd0ecu, "sceNetApctl", "sceNetApctlTerm"},
        {0xe2f91f9bu, "sceNetApctl", "sceNetApctlInit"},
        {0x2befdf23u, "sceNetApctl", "sceNetApctlGetInfo"},
        {0x36faabfbu, "sceAtrac3plus", "sceAtracGetNextSample"},
        {0x5d268707u, "sceAtrac3plus", "sceAtracGetStreamDataInfo"},
        {0x61eb33f5u, "sceAtrac3plus", "sceAtracReleaseAtracID"},
        {0x6a8c3cd5u, "sceAtrac3plus", "sceAtracDecodeData"},
        {0x7a20e7afu, "sceAtrac3plus", "sceAtracSetDataAndGetID"},
        {0x7db31251u, "sceAtrac3plus", "sceAtracAddStreamData"},
        {0x83e85ea0u, "sceAtrac3plus", "sceAtracGetSecondBufferInfo"},
        {0x868120b5u, "sceAtrac3plus", "sceAtracSetLoopNum"},
        {0x9ae849a7u, "sceAtrac3plus", "sceAtracGetRemainFrame"},
        {0xa2bba8beu, "sceAtrac3plus", "sceAtracGetSoundSample"},
        {0xe88f759bu, "sceAtrac3plus", "sceAtracGetInternalErrorInfo"},
        {0x04b7766eu, "scePower", "scePowerRegisterCallback"},
        {0xdfa8baf8u, "scePower", "scePowerUnregisterCallback"},
        {0x2a2a1e07u, "sceNetAdhocMatching", "sceNetAdhocMatchingInit"},
        {0x7945ecdau, "sceNetAdhocMatching", "sceNetAdhocMatchingTerm"},
        {0x42ec03acu, "IoFileMgrForUser", "sceIoWrite"},
        {0x54f5fb11u, "IoFileMgrForUser", "sceIoDevctl"},
        {0x6a638d83u, "IoFileMgrForUser", "sceIoRead"},
        {0x779103a0u, "IoFileMgrForUser", "sceIoRename"},
        {0x810c4bc3u, "IoFileMgrForUser", "sceIoClose"},
        {0x89aa9906u, "IoFileMgrForUser", "sceIoOpenAsync"},
        {0xa0b5a7c2u, "IoFileMgrForUser", "sceIoReadAsync"},
        {0xace946e8u, "IoFileMgrForUser", "sceIoGetstat"},
        {0xb293727fu, "IoFileMgrForUser", "sceIoChangeAsyncPriority"},
        {0xe23eec33u, "IoFileMgrForUser", "sceIoWaitAsync"},
        {0xff5940b6u, "IoFileMgrForUser", "sceIoCloseAsync"},
        {0x109f50bcu, "IoFileMgrForUser", "sceIoOpen"},
        {0x27eb27b8u, "IoFileMgrForUser", "sceIoLseek"},
        {0x3251ea56u, "IoFileMgrForUser", "sceIoPollAsync"},
        {0x35dbd746u, "IoFileMgrForUser", "sceIoWaitAsyncCB"},
        {0x092968f4u, "Kernel_Library", "sceKernelCpuSuspendIntr"},
        {0x5f10d406u, "Kernel_Library", "sceKernelCpuResumeIntr"},
        {0xb55249d2u, "Kernel_Library", "sceKernelIsCpuIntrEnable"},
        {0x05572a5fu, "LoadExecForUser", "sceKernelExitGame"},
        {0x4ac57943u, "LoadExecForUser", "sceKernelRegisterExitCallback"},
        {0x2e0911aau, "ModuleMgrForUser", "sceKernelUnloadModule"},
        {0xd675ebb8u, "ModuleMgrForUser", "sceKernelSelfStopUnloadModule"},
        {0xd8b73127u, "ModuleMgrForUser", "sceKernelGetModuleIdByAddress"},
        {0xf0a26395u, "ModuleMgrForUser", "sceKernelGetModuleId"},
        {0x50f0c1ecu, "ModuleMgrForUser", "sceKernelStartModule"},
        {0x977de386u, "ModuleMgrForUser", "sceKernelLoadModule"},
        {0xd1ff982au, "ModuleMgrForUser", "sceKernelStopModule"},
        {0x172d316eu, "StdioForUser", "sceKernelStdin"},
        {0xa6bab2e9u, "StdioForUser", "sceKernelStdout"},
        {0xf78ba90au, "StdioForUser", "sceKernelStderr"},
        {0x13a5abefu, "SysMemUserForUser", "sceKernelPrintf"},
        {0x237dbd4fu, "SysMemUserForUser", "sceKernelAllocPartitionMemory"},
        {0x7591c7dbu, "SysMemUserForUser", "sceKernelSetCompiledSdkVersion"},
        {0x9d9a5ba1u, "SysMemUserForUser", "sceKernelGetBlockHeadAddr"},
        {0xa291f107u, "SysMemUserForUser", "sceKernelMaxFreeMemSize"},
        {0xb6d61d02u, "SysMemUserForUser", "sceKernelFreePartitionMemory"},
        {0xf77d77cbu, "SysMemUserForUser", "sceKernelSetCompilerVersion"},
        {0xf919f628u, "SysMemUserForUser", "sceKernelTotalFreeMemSize"},
        {0xd59ead2fu, "ThreadManForUser", "sceKernelWakeupThread"},
        {0xd6da4ba1u, "ThreadManForUser", "sceKernelCreateSema"},
        {0xdb738f35u, "ThreadManForUser", "sceKernelGetSystemTime"},
        {0x278c0df5u, "ThreadManForUser", "sceKernelWaitThreadEnd"},
        {0xe81caf8fu, "ThreadManForUser", "sceKernelCreateCallback"},
        {0xea748e31u, "ThreadManForUser", "sceKernelChangeCurrentThreadAttr"},
        {0xedba5844u, "ThreadManForUser", "sceKernelDeleteCallback"},
        {0xef9e4c70u, "ThreadManForUser", "sceKernelDeleteEventFlag"},
        {0x27e22ec2u, "ThreadManForUser", "sceKernelResumeDispatchThread"},
        {0xf475845du, "ThreadManForUser", "sceKernelStartThread"},
        {0x28b6489cu, "ThreadManForUser", "sceKernelDeleteSema"},
        {0x293b45b8u, "ThreadManForUser", "sceKernelGetThreadId"},
        {0x30fd48f0u, "ThreadManForUser", "sceKernelPollEventFlag"},
        {0x349d6d6cu, "ThreadManForUser", "sceKernelCheckCallback"},
        {0x369ed59du, "ThreadManForUser", "sceKernelGetSystemTimeLow"},
        {0x383f7bccu, "ThreadManForUser", "sceKernelTerminateDeleteThread"},
        {0x3ad58b8cu, "ThreadManForUser", "sceKernelSuspendDispatchThread"},
        {0x3f53e640u, "ThreadManForUser", "sceKernelSignalSema"},
        {0x402fcf22u, "ThreadManForUser", "sceKernelWaitEventFlag"},
        {0x446d8de6u, "ThreadManForUser", "sceKernelCreateThread"},
        {0x4e3a1105u, "ThreadManForUser", "sceKernelWaitSema"},
        {0x55c20a00u, "ThreadManForUser", "sceKernelCreateEventFlag"},
        {0x58b1f937u, "ThreadManForUser", "sceKernelPollSema"},
        {0x616403bau, "ThreadManForUser", "sceKernelTerminateThread"},
        {0x71bc9871u, "ThreadManForUser", "sceKernelChangeThreadPriority"},
        {0x75156e8fu, "ThreadManForUser", "sceKernelResumeThread"},
        {0x812346e4u, "ThreadManForUser", "sceKernelClearEventFlag"},
        {0x17c1684eu, "ThreadManForUser", "sceKernelReferThreadStatus"},
        {0x82826f70u, "ThreadManForUser", "sceKernelSleepThreadCB"},
        {0x82bc5777u, "ThreadManForUser", "sceKernelGetSystemTimeWide"},
        {0x94416130u, "ThreadManForUser", "sceKernelGetThreadmanIdList"},
        {0x94aa61eeu, "ThreadManForUser", "sceKernelGetThreadCurrentPriority"},
        {0x9944f31fu, "ThreadManForUser", "sceKernelSuspendThread"},
        {0x9ace131eu, "ThreadManForUser", "sceKernelSleepThread"},
        {0x9fa03cd3u, "ThreadManForUser", "sceKernelDeleteThread"},
        {0xa66b0120u, "ThreadManForUser", "sceKernelReferEventFlagStatus"},
        {0xaa73c935u, "ThreadManForUser", "sceKernelExitThread"},
        {0xba6b92e2u, "ThreadManForUser", "sceKernelSysClock2USec"},
        {0xbc6febc5u, "ThreadManForUser", "sceKernelReferSemaStatus"},
        {0x1fb15a32u, "ThreadManForUser", "sceKernelSetEventFlag"},
        {0xceadeb47u, "ThreadManForUser", "sceKernelDelayThread"},
        {0x6ad345d7u, "UtilsForUser", "sceKernelSetGPO"},
        {0x71ec4271u, "UtilsForUser", "sceKernelLibcGettimeofday"},
        {0x79d1c3fau, "UtilsForUser", "sceKernelDcacheWritebackAll"},
        {0x91e4f6a7u, "UtilsForUser", "sceKernelLibcClock"},
        {0xb435dec5u, "UtilsForUser", "sceKernelDcacheWritebackInvalidateAll"},
        {0xbfa98062u, "UtilsForUser", "sceKernelDcacheInvalidateRange"},
        {0x27cc57f0u, "UtilsForUser", "sceKernelLibcTime"},
        {0x090ccb3fu, "sceSuspendForUser", "sceKernelPowerTick"},
        {0x3aee7261u, "sceSuspendForUser", "sceKernelPowerUnlock"},
        {0xa14f40b2u, "sceSuspendForUser", "sceKernelVolatileMemTryLock"},
        {0xa569e425u, "sceSuspendForUser", "sceKernelVolatileMemUnlock"},
        {0xeadb1bd7u, "sceSuspendForUser", "sceKernelPowerLock"},
        {0x0b588501u, "sceCtrl", "sceCtrlReadLatch"},
        {0x1f4011e6u, "sceCtrl", "sceCtrlSetSamplingMode"},
        {0x1f803938u, "sceCtrl", "sceCtrlReadBufferPositive"},
        {0x3a622550u, "sceCtrl", "sceCtrlPeekBufferPositive"},
        {0x6a2774f3u, "sceCtrl", "sceCtrlSetSamplingCycle"},
        {0xa7144800u, "sceCtrl", "sceCtrlSetIdleCancelThreshold"},
        {0xb1d0e5cdu, "sceCtrl", "sceCtrlPeekLatch"},
        {0x0e20f177u, "sceDisplay", "sceDisplaySetMode"},
        {0x289d82feu, "sceDisplay", "sceDisplaySetFrameBuf"},
        {0x984c27e7u, "sceDisplay", "sceDisplayWaitVblankStart"},
        {0x9c6eaad7u, "sceDisplay", "sceDisplayGetVcount"},
        {0xdba6c4c4u, "sceDisplay", "sceDisplayGetFramePerSec"},
        {0x03444eb4u, "sceGe_user", "sceGeListSync"},
        {0x05db22ceu, "sceGe_user", "sceGeUnsetCallback"},
        {0x1f6752adu, "sceGe_user", "sceGeEdramGetSize"},
        {0xa4fc06a4u, "sceGe_user", "sceGeSetCallback"},
        {0xab49e76au, "sceGe_user", "sceGeListEnQueue"},
        {0xe47e40e4u, "sceGe_user", "sceGeEdramGetAddr"},
        {0xc69bebceu, "sceOpenPSID", "sceOpenPSIDGetOpenPSID"},
        {0x224c5f44u, "sceNetResolver", "sceNetResolverStartNtoA"},
        {0x244172afu, "sceNetResolver", "sceNetResolverCreate"},
        {0x94523e09u, "sceNetResolver", "sceNetResolverDelete"},
        {0xca04a2b9u, "InterruptManager", "sceKernelRegisterSubIntrHandler"},
        {0xd61e6961u, "InterruptManager", "sceKernelReleaseSubIntrHandler"},
        {0xfb8e22ecu, "InterruptManager", "sceKernelEnableSubIntr"},
    };
    return kEntries;
}

NidTable::NidTable() {
    register_default_handlers();
}

NidTable& NidTable::global() {
    static NidTable instance;
    return instance;
}

const NidEntry* NidTable::find_known(uint32_t nid) const noexcept {
    for (const auto& entry : known_entries()) {
        if (entry.nid == nid) {
            return &entry;
        }
    }
    return nullptr;
}

void NidTable::register_handler(uint32_t nid, const char* lib_name, const char* func_name, NidHandler fn) {
    handlers_[nid] = RegisteredNid{lib_name, func_name, fn};
}

void NidTable::register_default_handlers() {
    handlers_.clear();
    const auto& entries = known_entries();
    handlers_.reserve(entries.size());

    for (const auto& e : entries) {
        NidHandler fn = hle_return_zero;
        if (e.nid == 0x293b45b8u) fn = hle_sceKernelGetThreadId;
        else if (e.nid == 0xf0a26395u) fn = hle_sceKernelGetModuleId;
        else if (e.nid == 0xa291f107u) fn = hle_sceKernelMaxFreeMemSize;
        else if (e.nid == 0xf919f628u) fn = hle_sceKernelTotalFreeMemSize;
        else if (e.nid == 0xe47e40e4u) fn = hle_sceGeEdramGetAddr;
        else if (e.nid == 0x1f6752adu) fn = hle_sceGeEdramGetSize;
        else if (e.nid == 0xc41c2853u) fn = hle_sceRtcGetTickResolution;
        else if (e.nid == 0xdba6c4c4u) fn = hle_sceDisplayGetFramePerSec;
        else if (e.nid == 0x05572a5fu) fn = hle_sceKernelExitGame;
        else if (e.nid == 0x617f3fe6u) fn = hle_sceDmacMemcpy;
        else if (e.nid == 0xa5da2406u) fn = hle_sceUtilityGetSystemParamInt;
        else if (e.nid == 0x34b78343u) fn = hle_sceUtilityGetSystemParamString;
        else if (e.nid == 0x50c4cd57u) fn = hle_sceUtilitySavedataInitStart;
        else if (e.nid == 0x8874dbe0u) fn = hle_sceUtilitySavedataGetStatus;
        else if (e.nid == 0xd4b95ffbu) fn = hle_sceUtilitySavedataUpdate;
        else if (e.nid == 0x9790b33cu) fn = hle_sceUtilitySavedataShutdownStart;
        else if (e.nid == 0x092968f4u) fn = hle_sceKernelCpuSuspendIntr;
        else if (e.nid == 0x5f10d406u) fn = hle_sceKernelCpuResumeIntr;
        else if (e.nid == 0xb55249d2u) fn = hle_sceKernelIsCpuIntrEnable;
        handlers_[e.nid] = RegisteredNid{e.library, e.name, fn};
    }
}

void NidTable::dispatch(
    uint32_t nid, const char* lib_name, const char* func_name, CpuContext& ctx, GuestMemory& mem) const {
    if (nid == 0x1f803938u || nid == 0x3a622550u) {
        static uint64_t ctrl_calls = 0;
        ++ctrl_calls;
        if (ctrl_calls <= 2 || ctrl_calls == 10 || ctrl_calls == 100 || (ctrl_calls % 500) == 0) {
            const uint32_t caller_ra = mem.is_valid(ctx.gpr[29] + 0x4Cu, 4u) ? mem.read32(ctx.gpr[29] + 0x4Cu) : 0u;
            std::fprintf(stderr, "[psp-hle][ctrl] %s call #%llu ra=0x%08X caller=0x%08X\n",
                         nid == 0x1f803938u ? "sceCtrlReadBufferPositive" : "sceCtrlPeekBufferPositive",
                         static_cast<unsigned long long>(ctrl_calls), ctx.gpr[31], caller_ra);
        }
    }
    const auto it = handlers_.find(nid);
    if (it != handlers_.end()) {
        if (strict_logging_ && it->second.handler == hle_return_zero && logged_nids_.insert(nid).second) {
            std::fprintf(stderr, "[psp-hle][nid-stub] %s::%s (0x%08X) a0=0x%08X a1=0x%08X\n",
                         it->second.lib_name ? it->second.lib_name : (lib_name ? lib_name : "?"),
                         it->second.func_name ? it->second.func_name : (func_name ? func_name : "?"),
                         nid, ctx.gpr[4], ctx.gpr[5]);
        }
        if (it->second.handler) {
            it->second.handler(ctx, mem);
            if (g_cpu_intr_enabled != 0u) kernel_note_call(nid, it->second.func_name);
        }
        return;
    }

    if (logged_nids_.insert(nid).second) {
        std::fprintf(stderr, "[psp-hle][nid-UNKNOWN] %s::%s (0x%08X) ra=0x%08X\n",
                     lib_name ? lib_name : "?",
                     func_name ? func_name : "?",
                     nid, ctx.gpr[31]);
    }
    ctx.gpr[2] = 0u;
}

} // namespace psp_hle
