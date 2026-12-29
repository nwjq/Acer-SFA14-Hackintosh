// SPDX-License-Identifier: MIT
#pragma once
#include "AcerKeyLightState.h"
#include "AcerKeyLightProbe.h"

// Opt-in test image only. The on-screen value represents the OS request,
// never a measured EC level. No registers are written by this device.
class AcerKeyLight : public IOHIDDevice {
    OSDeclareDefaultStructors(AcerKeyLight);
    IOLock *lock = nullptr;
    acer_keys::State state;
public:
    void free() override {
        if (lock) IOLockFree(lock);
        IOHIDDevice::free();
    }
    bool initLight() {
        if (!IOHIDDevice::init()) return false;
        lock = IOLockAlloc();
        if (!lock) return false;
        setProperty("Built-In", kOSBooleanTrue);
        setProperty("HIDDefaultBehavior", kOSBooleanTrue);
        setProperty("KeyboardUniqueID", 0x048d8987ULL, 32);
        return true;
    }
    IOReturn newReportDescriptor(IOMemoryDescriptor **out) const override {
        static const uint8_t desc[] = {
            0x06,0,0xff,0x09,0x0f,0xa1,1,
            0x85,1,0x67,0xe1,0,0,1,0x55,0x0d,0x06,0x70,0xff,
            9,1,0x15,0,0x26,0x44,0x39,0x75,32,0x95,1,0xb1,0x42,
            9,2,0x66,1,0x10,0x55,0x0d,0x15,0,0x27,255,255,0,0,0xb1,0x42,
            0x85,3,9,3,0x15,0,0x25,1,0x75,8,0xb1,0x42,
            9,4,0x66,1,0x10,0x55,0x0d,0x15,0,0x27,255,255,0,0,0x75,32,0xb1,0x42,0xc0
        };
        if(!out) return kIOReturnBadArgument;
        *out=IOBufferMemoryDescriptor::withBytes(desc,sizeof(desc), kIODirectionOutIn);
        return *out ? kIOReturnSuccess : kIOReturnNoMemory;
    }
    // 26C62 binds CoreBrightness to this virtual lighting interface.
    // Using the I2C keyboard's own VID/PID gave zero backlight devices.
    OSString *newTransportString() const override { return OSString::withCString("USB"); }
    OSString *newManufacturerString() const override { return OSString::withCString("Acer"); }
    OSString *newProductString() const override { return OSString::withCString("Keyboard Backlight"); }
    OSNumber *newVendorIDNumber() const override { return OSNumber::withNumber(0x05acULL,32); }
    OSNumber *newProductIDNumber() const override { return OSNumber::withNumber(0x0342ULL,32); }
    OSNumber *newReportIntervalNumber() const override { return OSNumber::withNumber(8000ULL,32); }
    OSNumber *newPrimaryUsagePageNumber() const override { return OSNumber::withNumber(0xff00ULL,32); }
    OSNumber *newPrimaryUsageNumber() const override { return OSNumber::withNumber(0x0fULL,32); }
    IOReturn getReport(IOMemoryDescriptor *report, IOHIDReportType type, IOOptionBits options) override {
        if (!report || type != kIOHIDReportTypeFeature) return kIOReturnUnsupported;
        const auto id = static_cast<uint8_t>(options);
        const auto len = acer_keys::State::size(id);
        if (!len) return kIOReturnUnsupported;
        if (report->getLength() < len) return kIOReturnNoSpace;
        uint8_t bytes[9];
        IOLockLock(lock);
        const bool valid = state.read(id, bytes, sizeof(bytes));
        IOLockUnlock(lock);
        return valid && report->writeBytes(0, bytes, len) == len ? kIOReturnSuccess : kIOReturnIOError;
    }

    IOReturn setReport(IOMemoryDescriptor *report, IOHIDReportType type, IOOptionBits) override {
        if (!report || type != kIOHIDReportTypeFeature) return kIOReturnUnsupported;
        uint8_t bytes[9];
        const auto len = report->getLength();
        if (len > sizeof(bytes) || report->readBytes(0, bytes, len) != len) return kIOReturnBadArgument;
        IOLockLock(lock);
        const bool valid = state.update(bytes, len);
        if (valid) {
            setProperty("LightRequest", state.brightness, 32);
            setProperty("LightEnabled", state.enabled ? kOSBooleanTrue : kOSBooleanFalse);
            setProperty("LightTarget", state.output(), 32);
        }
        IOLockUnlock(lock);
        return valid ? kIOReturnSuccess : kIOReturnBadArgument;
    }
};
OSDefineMetaClassAndStructors(AcerKeyLight, IOHIDDevice);

static AcerKeyLight *gAcerKeyLight;
static void startKeyLight(IOService *provider) {
    if (gAcerKeyLight || !provider || !provider->getProperty("AcerPanel")) return;
    AcerKeyLight *dev = OSTypeAlloc(AcerKeyLight);
    if (!dev) return;
    if (dev->initLight() && dev->attach(provider)) {
        if (dev->start(provider)) {
            gAcerKeyLight = dev;
            sysctl_register_oid(&sysctl__debug_acer_keys);
            dev->registerService();
            IOService::publishResource("KeyboardBacklight");
            return;
        }
        dev->detach(provider);
    }
    dev->release();
}

static void stopKeyLight() {
    if (!gAcerKeyLight) return;
    sysctl_unregister_oid(&sysctl__debug_acer_keys);
    gAcerKeyLight->terminate();
    OSSafeReleaseNULL(gAcerKeyLight);
}
