// SPDX-License-Identifier: MPL-2.0
// Compiled inside wgpu-native. All calls require exclusive access to the device queue.
use super::*;
use ash::vk;
use std::os::fd::{BorrowedFd, IntoRawFd};
use wgt::TextureUses as Uses;

// Only DMA-BUF devices need external binary semaphore FDs. Use the pinned
// HAL's device creation hook so the extension list stays in sync with Vulkan.
pub(super) fn request_device(
    context: &Context,
    id: id::AdapterId,
    desc: &wgc::device::DeviceDescriptor,
) -> Result<(id::DeviceId, id::QueueId), wgc::instance::RequestDeviceError> {
    let features = desc.required_features;
    let ordinary = || context.adapter_request_device(id, desc, None, None);
    if !features.contains(wgt::Features::VULKAN_EXTERNAL_MEMORY_DMA_BUF)
        || !context.adapter_features(id).contains(features)
        || !desc
            .required_limits
            .check_limits(&context.adapter_limits(id))
        || (features.intersects(wgt::Features::all_experimental_mask())
            && !desc.experimental_features.is_enabled())
    {
        return ordinary();
    }

    let Some(adapter) = (unsafe { context.adapter_as_hal::<hal::api::Vulkan>(id) }) else {
        return ordinary();
    };
    let extension = ash::khr::external_semaphore_fd::NAME;
    if !adapter
        .physical_device_capabilities()
        .supports_extension(extension)
    {
        return Err(wgc::instance::RequestDeviceError::UnsupportedFeature(
            wgt::Features::VULKAN_EXTERNAL_MEMORY_DMA_BUF,
        ));
    }
    // The adapter supports the requested features, limits and added extension.
    // Hand the opened device back to the same adapter with the same descriptor.
    let open = unsafe {
        adapter.open_with_callback(
            features,
            &desc.required_limits,
            &desc.memory_hints,
            Some(Box::new(move |args| {
                if !args.extensions.contains(&extension) {
                    args.extensions.push(extension);
                }
            })),
        )
    }
    .map_err(wgc::device::DeviceError::from_hal)?;
    drop(adapter);
    unsafe { context.create_device_from_hal(id, open.into(), desc, None, None) }
}

#[no_mangle]
pub unsafe extern "C" fn rsDeviceImportDmaBuf(
    device: native::WGPUDevice,
    descriptor: &native::WGPUTextureDescriptor,
    fd: i32,
    modifier: u64,
    stride: u32,
    offset: u64,
) -> native::WGPUTexture {
    import(
        device.as_ref().unwrap(),
        descriptor,
        fd,
        modifier,
        stride,
        offset,
    )
    .unwrap_or(std::ptr::null())
}

unsafe fn import(
    device: &WGPUDeviceImpl,
    d: &native::WGPUTextureDescriptor,
    fd: i32,
    modifier: u64,
    stride: u32,
    offset: u64,
) -> Option<native::WGPUTexture> {
    let context = &device.context;
    let gpu = context.device_as_hal::<hal::api::Vulkan>(device.id)?;
    if !gpu
        .enabled_device_extensions()
        .contains(&ash::khr::external_semaphore_fd::NAME)
    {
        return None;
    }
    let mut props = vk::ExternalSemaphoreProperties::default();
    gpu.shared_instance()
        .raw_instance()
        .get_physical_device_external_semaphore_properties(
            gpu.raw_physical_device(),
            &vk::PhysicalDeviceExternalSemaphoreInfo::default()
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD),
            &mut props,
        );
    let required = vk::ExternalSemaphoreFeatureFlags::IMPORTABLE
        | vk::ExternalSemaphoreFeatureFlags::EXPORTABLE;
    if !props.external_semaphore_features.contains(required) {
        return None;
    }
    let desc = wgt::TextureDescriptor {
        label: None,
        size: conv::map_extent3d(&d.size),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgt::TextureDimension::D2,
        format: conv::map_texture_format(d.format)?,
        usage: from_u64_bits(d.usage)?,
        view_formats: vec![],
    };
    let mut usage = Uses::COPY_SRC | Uses::COPY_DST;
    if desc.usage.contains(wgt::TextureUsages::TEXTURE_BINDING) {
        usage |= Uses::RESOURCE;
    }
    if desc.usage.contains(wgt::TextureUsages::RENDER_ATTACHMENT) {
        usage |= Uses::COLOR_TARGET;
    }
    let image = gpu
        .texture_from_dmabuf_fd(
            BorrowedFd::borrow_raw(fd).try_clone_to_owned().ok()?,
            &hal::TextureDescriptor {
                label: None,
                size: desc.size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: desc.dimension,
                format: desc.format,
                usage,
                memory_flags: hal::MemoryFlags::empty(),
                view_formats: vec![],
            },
            modifier,
            stride.into(),
            offset,
        )
        .ok()?;
    drop(gpu);
    // BeginAccess establishes this layout before any WebGPU commands can run.
    let (id, error) =
        context.create_texture_from_hal(Box::new(image), device.id, &desc, Uses::COPY_SRC, None);
    if error.is_some() {
        context.texture_drop(id);
        return None;
    }
    Some(Arc::into_raw(Arc::new(WGPUTextureImpl {
        context: context.clone(),
        id,
        error_sink: device.error_sink.clone(),
        surface: None,
        data: TextureData {
            usage: d.usage,
            dimension: d.dimension,
            size: d.size,
            format: d.format,
            mip_level_count: 1,
            sample_count: 1,
        },
    })))
}

// Reconcile wgpu's tracker with the release barrier, including pending queue writes.
fn prepare_release(device: &WGPUDeviceImpl, texture: &WGPUTextureImpl) -> Option<()> {
    let ctx = &device.context;
    let (encoder, err) = ctx.device_create_command_encoder(device.id, &Default::default(), None);
    if err.is_some()
        || ctx
            .command_encoder_transition_resources(
                encoder,
                std::iter::empty(),
                std::iter::once(wgt::TextureTransition {
                    texture: texture.id,
                    selector: None,
                    state: Uses::COPY_SRC,
                }),
            )
            .is_err()
    {
        ctx.command_encoder_drop(encoder);
        return None;
    }
    let (cmd, err) = ctx.command_encoder_finish(encoder, &Default::default(), None);
    ctx.command_encoder_drop(encoder);
    let ok = err.is_none() && ctx.queue_submit(device.queue.id, &[cmd]).is_ok();
    ctx.command_buffer_drop(cmd);
    ok.then_some(())
}

#[no_mangle]
pub unsafe extern "C" fn rsTextureAccess(
    device: native::WGPUDevice,
    texture: native::WGPUTexture,
    begin: u8,
    initialized: u8,
    old: i32,
    new: i32,
    wait_fd: i32,
) -> i32 {
    access(
        device.as_ref().unwrap(),
        texture.as_ref().unwrap(),
        begin != 0,
        initialized != 0,
        old,
        new,
        wait_fd,
    )
    .unwrap_or(-2)
}

unsafe fn access(
    device: &WGPUDeviceImpl,
    texture: &WGPUTextureImpl,
    begin: bool,
    initialized: bool,
    old: i32,
    new: i32,
    wait_fd: i32,
) -> Option<i32> {
    if !begin {
        prepare_release(device, texture)?;
    }
    let gpu = device
        .context
        .device_as_hal::<hal::api::Vulkan>(device.id)?;
    let tex = device
        .context
        .texture_as_hal::<hal::api::Vulkan>(texture.id)?;
    let dev = gpu.raw_device();
    let family = gpu.queue_family_index();
    let queue = gpu.raw_queue();
    let ext =
        ash::khr::external_semaphore_fd::Device::new(gpu.shared_instance().raw_instance(), dev);
    let sync = vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD;
    let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(sync);
    let mut info = vk::SemaphoreCreateInfo::default();
    if !begin {
        info = info.push_next(&mut export);
    }
    let pool = dev
        .create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )
        .ok()?;
    let semaphore = dev.create_semaphore(&info, None);
    let result = (|| {
        let sem = *semaphore.as_ref().ok()?;
        let cmd = dev
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .ok()?[0];
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .ok()?;
        let image = tex.raw_handle();
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let rw = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let external = vk::QUEUE_FAMILY_EXTERNAL;
        let barrier = |src, dst, before, after| {
            let b = vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(range)
                .src_queue_family_index(src)
                .dst_queue_family_index(dst)
                .old_layout(before)
                .new_layout(after)
                .src_access_mask(if src == external {
                    vk::AccessFlags::empty()
                } else {
                    rw
                })
                .dst_access_mask(if dst == external {
                    vk::AccessFlags::empty()
                } else {
                    rw
                });
            dev.cmd_pipeline_barrier(cmd, all, all, vk::DependencyFlags::empty(), &[], &[], &[b]);
        };
        use vk::ImageLayout as L;
        let tracked = L::TRANSFER_SRC_OPTIMAL;
        if begin {
            let layout = if initialized {
                let next = L::from_raw(new);
                barrier(external, family, L::from_raw(old), next);
                next
            } else {
                barrier(external, family, L::UNDEFINED, L::TRANSFER_DST_OPTIMAL);
                dev.cmd_clear_color_image(
                    cmd,
                    image,
                    L::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue { uint32: [0; 4] },
                    &[range],
                );
                L::TRANSFER_DST_OPTIMAL
            };
            barrier(family, family, layout, tracked);
        } else {
            barrier(family, external, tracked, L::GENERAL);
        }
        dev.end_command_buffer(cmd).ok()?;
        let mut submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        let sems = [sem];
        let stages = [all];
        if !begin {
            submit = submit.signal_semaphores(&sems);
        } else if wait_fd >= 0 {
            let fd = BorrowedFd::borrow_raw(wait_fd).try_clone_to_owned().ok()?;
            use std::os::fd::AsRawFd;
            ext.import_semaphore_fd(
                &vk::ImportSemaphoreFdInfoKHR::default()
                    .semaphore(sem)
                    .flags(vk::SemaphoreImportFlags::TEMPORARY)
                    .handle_type(sync)
                    .fd(fd.as_raw_fd()),
            )
            .ok()?;
            let _ = fd.into_raw_fd();
            submit = submit.wait_semaphores(&sems).wait_dst_stage_mask(&stages);
        }
        dev.queue_submit(queue, &[submit], vk::Fence::null()).ok()?;
        let result = if begin {
            Some(-1)
        } else {
            ext.get_semaphore_fd(
                &vk::SemaphoreGetFdInfoKHR::default()
                    .semaphore(sem)
                    .handle_type(sync),
            )
            .ok()
        };
        // Keep the temporary pool and binary semaphore alive through submission.
        if dev.queue_wait_idle(queue).is_err() {
            if let Some(fd) = result.filter(|fd| *fd >= 0) {
                use std::os::fd::{FromRawFd, OwnedFd};
                drop(OwnedFd::from_raw_fd(fd));
            }
            return None;
        }
        result
    })();
    if let Ok(sem) = semaphore {
        dev.destroy_semaphore(sem, None);
    }
    dev.destroy_command_pool(pool, None);
    result
}
