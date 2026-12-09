-- phpMyAdmin SQL Dump
-- version 5.2.1
-- https://www.phpmyadmin.net/
--
-- Host: localhost
-- Generation Time: Dec 09, 2026 at 08:21 PM
-- Server version: 10.4.28-MariaDB
-- PHP Version: 8.2.4

SET SQL_MODE = "NO_AUTO_VALUE_ON_ZERO";
START TRANSACTION;
SET time_zone = "+00:00";


/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!40101 SET NAMES utf8mb4 */;

--
-- Database: `video auto`
--

-- --------------------------------------------------------

--
-- Table structure for table `jobs`
--

CREATE TABLE `jobs` (
  `id` varchar(64) NOT NULL,
  `video_id` int(11) DEFAULT NULL,
  `job_type` varchar(64) NOT NULL,
  `status` varchar(32) NOT NULL DEFAULT 'queued',
  `progress` int(11) NOT NULL DEFAULT 0,
  `message` varchar(512) DEFAULT '',
  `result_json` longtext DEFAULT NULL,
  `error_message` text DEFAULT NULL,
  `created_at` timestamp NOT NULL DEFAULT current_timestamp(),
  `updated_at` timestamp NOT NULL DEFAULT current_timestamp() ON UPDATE current_timestamp()
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- --------------------------------------------------------

--
-- Table structure for table `rendered_clips`
--

CREATE TABLE `rendered_clips` (
  `id` int(11) NOT NULL,
  `video_id` int(11) NOT NULL,
  `hook_id` int(11) NOT NULL,
  `job_id` varchar(64) DEFAULT '',
  `aspect_ratio` varchar(16) NOT NULL DEFAULT '9:16',
  `crop_mode` varchar(32) NOT NULL DEFAULT 'smart_face',
  `caption_language` varchar(32) NOT NULL DEFAULT 'bilingual',
  `caption_style` varchar(32) NOT NULL DEFAULT 'bounce_pop',
  `caption_font` varchar(32) NOT NULL DEFAULT 'modern_sans',
  `bounce_animation` tinyint(1) NOT NULL DEFAULT 1,
  `show_hook_banner` tinyint(1) NOT NULL DEFAULT 1,
  `auto_cut_silence` tinyint(1) NOT NULL DEFAULT 1,
  `scene_detect` tinyint(1) NOT NULL DEFAULT 1,
  `raw_clip_path` varchar(512) DEFAULT '',
  `edited_clip_path` varchar(512) DEFAULT '',
  `duration_seconds` float DEFAULT 0,
  `file_size_bytes` bigint(20) DEFAULT 0,
  `status` varchar(64) NOT NULL DEFAULT 'pending',
  `progress` int(11) NOT NULL DEFAULT 0,
  `status_message` varchar(255) DEFAULT '',
  `error_message` text DEFAULT NULL,
  `settings_json` longtext DEFAULT NULL,
  `created_at` timestamp NOT NULL DEFAULT current_timestamp(),
  `updated_at` timestamp NOT NULL DEFAULT current_timestamp() ON UPDATE current_timestamp()
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- --------------------------------------------------------

--
-- Table structure for table `videos`
--

CREATE TABLE `videos` (
  `id` int(11) NOT NULL,
  `youtube_id` varchar(32) NOT NULL,
  `video_url` varchar(512) NOT NULL,
  `title` varchar(512) NOT NULL,
  `channel` varchar(255) DEFAULT '',
  `duration_seconds` int(11) NOT NULL DEFAULT 0,
  `thumbnail_url` varchar(512) DEFAULT '',
  `transcript_language` varchar(64) DEFAULT '',
  `transcript_source` varchar(64) DEFAULT '',
  `transcript_text` mediumtext DEFAULT NULL,
  `hooks_json_path` varchar(512) DEFAULT '',
  `raw_hooks_json` longtext DEFAULT NULL,
  `full_video_path` varchar(512) DEFAULT '',
  `status` varchar(64) NOT NULL DEFAULT 'analyzed',
  `created_at` timestamp NOT NULL DEFAULT current_timestamp(),
  `updated_at` timestamp NOT NULL DEFAULT current_timestamp() ON UPDATE current_timestamp()
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- --------------------------------------------------------

--
-- Table structure for table `wow_hooks`
--

CREATE TABLE `wow_hooks` (
  `id` int(11) NOT NULL,
  `video_id` int(11) NOT NULL,
  `hook_index` int(11) NOT NULL,
  `start_time` varchar(16) NOT NULL,
  `end_time` varchar(16) NOT NULL,
  `start_seconds` int(11) NOT NULL,
  `end_seconds` int(11) NOT NULL,
  `duration_seconds` int(11) NOT NULL,
  `wow_factor_en` text DEFAULT NULL,
  `wow_factor_si` text DEFAULT NULL,
  `hook_en` text DEFAULT NULL,
  `hook_si` text DEFAULT NULL,
  `summary_en` text DEFAULT NULL,
  `summary_si` text DEFAULT NULL,
  `caption_en` text DEFAULT NULL,
  `caption_si` text DEFAULT NULL,
  `confidence` enum('high','medium','low') NOT NULL DEFAULT 'medium',
  `is_selected` tinyint(1) NOT NULL DEFAULT 0,
  `created_at` timestamp NOT NULL DEFAULT current_timestamp()
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

--
-- Indexes for dumped tables
--

--
-- Indexes for table `jobs`
--
ALTER TABLE `jobs`
  ADD PRIMARY KEY (`id`),
  ADD KEY `idx_jobs_video` (`video_id`);

--
-- Indexes for table `rendered_clips`
--
ALTER TABLE `rendered_clips`
  ADD PRIMARY KEY (`id`),
  ADD KEY `idx_clips_video` (`video_id`),
  ADD KEY `idx_clips_hook` (`hook_id`),
  ADD KEY `idx_clips_job` (`job_id`);

--
-- Indexes for table `videos`
--
ALTER TABLE `videos`
  ADD PRIMARY KEY (`id`),
  ADD UNIQUE KEY `uq_youtube_id` (`youtube_id`);

--
-- Indexes for table `wow_hooks`
--
ALTER TABLE `wow_hooks`
  ADD PRIMARY KEY (`id`),
  ADD KEY `idx_wow_hooks_video` (`video_id`);

--
-- AUTO_INCREMENT for dumped tables
--

--
-- AUTO_INCREMENT for table `rendered_clips`
--
ALTER TABLE `rendered_clips`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=27;

--
-- AUTO_INCREMENT for table `videos`
--
ALTER TABLE `videos`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=10;

--
-- AUTO_INCREMENT for table `wow_hooks`
--
ALTER TABLE `wow_hooks`
  MODIFY `id` int(11) NOT NULL AUTO_INCREMENT, AUTO_INCREMENT=82;

--
-- Constraints for dumped tables
--

--
-- Constraints for table `rendered_clips`
--
ALTER TABLE `rendered_clips`
  ADD CONSTRAINT `fk_clips_hook` FOREIGN KEY (`hook_id`) REFERENCES `wow_hooks` (`id`) ON DELETE CASCADE,
  ADD CONSTRAINT `fk_clips_video` FOREIGN KEY (`video_id`) REFERENCES `videos` (`id`) ON DELETE CASCADE;

--
-- Constraints for table `wow_hooks`
--
ALTER TABLE `wow_hooks`
  ADD CONSTRAINT `fk_wow_hooks_video` FOREIGN KEY (`video_id`) REFERENCES `videos` (`id`) ON DELETE CASCADE;
COMMIT;

/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
