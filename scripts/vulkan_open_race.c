// Opens and closes a Vulkan device over and over, with no work at all. Without forja and without wgpu:
//
//   cc -O1 scripts/vulkan_open_race.c -o /tmp/vulkan_open_race -lvulkan -lpthread
//   VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json /tmp/vulkan_open_race THREADS TIMES [keep]
//
// With `keep`, an instance stays open from start to end, so that the driver is never unloaded.
// Prints the openings that failed, by error: -4 is VK_ERROR_DEVICE_LOST.
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>

static int times;
static int failed[64], made;

static void count(VkResult r) {
    if (r == VK_SUCCESS) __atomic_add_fetch(&made, 1, __ATOMIC_RELAXED);
    else __atomic_add_fetch(&failed[-r & 63], 1, __ATOMIC_RELAXED);
}

static void *work(void *unused) {
    (void)unused;
    for (int i = 0; i < times; i++) {
        VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
        VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
        VkInstance instance;
        VkResult r = vkCreateInstance(&info, 0, &instance);
        if (r) {
            count(r);
            continue;
        }
        uint32_t cards = 1, families = 16, family = 0;
        VkPhysicalDevice card;
        r = vkEnumeratePhysicalDevices(instance, &cards, &card);
        if (r >= 0 && cards) {
            VkQueueFamilyProperties all[16];
            vkGetPhysicalDeviceQueueFamilyProperties(card, &families, all);
            while (family + 1 < families && !(all[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) family++;
            float one = 1;
            VkDeviceQueueCreateInfo queue = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &one};
            VkDeviceCreateInfo desc = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue};
            VkDevice device;
            r = vkCreateDevice(card, &desc, 0, &device);
            count(r);
            if (!r) {
                vkDeviceWaitIdle(device);
                vkDestroyDevice(device, 0);
            }
        }
        vkDestroyInstance(instance, 0);
    }
    return 0;
}

int main(int argc, char **argv) {
    int threads = argc > 1 ? atoi(argv[1]) : 1;
    times = argc > 2 ? atoi(argv[2]) : 100;
    if (argc > 3) {
        VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        VkInstance kept;
        uint32_t cards = 0;
        if (vkCreateInstance(&info, 0, &kept) || vkEnumeratePhysicalDevices(kept, &cards, 0)) return 2;
    }
    pthread_t all[64];
    for (int i = 0; i < threads; i++) pthread_create(&all[i], 0, work, 0);
    for (int i = 0; i < threads; i++) pthread_join(all[i], 0);
    printf("opened %d", made);
    for (int i = 0; i < 64; i++) if (failed[i]) printf(", %d gave %d", failed[i], -i);
    puts("");
    return 0;
}
