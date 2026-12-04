# Atlas platform firmware release notes

Synthetic documentation for the local-rag evaluation project. All Atlas products, versions, identifiers and policies are fictional; this is not HP documentation.

## Reading the release history

Firmware identifiers include a platform prefix. AA14, AP16 and AS01 have independent version sequences. A higher version number for one platform does not imply a newer or more capable release for another. The current validated versions in this knowledge-base snapshot are AA14-2.4, AP16-3.3 and AS01-1.7. The history below records changes to earlier releases; historical behavior should not be interpreted as the behavior of all supported versions.

## AA14 notebook history

AA14-2.1 introduced improved battery charging status reporting. It did not expose the NPU execution interface required by Atlas Runtime 1.8. On this firmware, the presence of the NPU in the hardware inventory is not enough for the runtime to initialize it.

AA14-2.2 added the required NPU execution interface and enabled its automatic initialization during a cold boot. The driver is still required separately. After installing this release, shut down and start the system before verifying NPU discovery if the update utility requests a full power cycle.

AA14-2.3 corrected an issue in which the NPU interface could disappear after waking from sleep. The previous workaround was to restart Windows, which restored device discovery until the next affected resume. The fix does not address the separate NPU driver 7.3.15 reset issue.

AA14-2.4 improved fan ramp smoothing during repeated short CPU workloads. It did not change the 90 C processor thermal threshold or the external-power profile limits. The release is the current validated Air firmware for the snapshot.

## AP16 notebook history

AP16-3.0 improved graphics-device enumeration but did not provide the NPU interface required by Runtime 1.8. AP16-3.1 introduced that interface. AP16-3.2 corrected a resume failure affecting discrete GPU discovery after the notebook was undocked while asleep. This issue concerns graphics discovery rather than the Air NPU resume defect.

AP16-3.3 improved detection of the supplied 135 W adapter when switching from USB-C charging. Affected earlier versions could retain the lower charging profile until the next reboot. The update restores correct selection of the existing power limits; it does not raise the full-power Performance limit beyond 45 W.

## AS01 workstation history

AS01-1.5 corrected reporting of the second NVMe connector. AS01-1.6 adjusted the rear exhaust fan response during sustained processor workloads. AS01-1.7 corrected a diagnostic sensor-label issue that could cause the processor package and graphics temperatures to be displayed under the wrong labels. The release changes reporting rather than the actual processor protection threshold of 92 C. None of the Studio releases adds NPU hardware or NPU execution support.

## Update policy

The signed update utility rejects a mismatched platform identifier. It also rejects rollback to an earlier release unless an authorized recovery procedure explicitly permits that downgrade. A successful update should be followed by verification of the installed version and device discovery. Do not use a firmware update as a first response to every runtime error; check whether the release notes describe the observed behavior and whether the relevant driver is compatible.
